"""Replace fixed sleep() with frame-diff based change + settle detection."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .geometry import Frame, Rect

THUMB_W = 192


def thumb(frame: Frame, masks: list[Rect] | None = None) -> np.ndarray:
    """Small grayscale thumbnail; masked screen rects (clock, caret, spinners) zeroed out."""
    h, w = frame.image.shape[:2]
    f = THUMB_W / w if w > THUMB_W else 1.0
    g = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
    if f != 1.0:
        g = cv2.resize(g, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_NEAREST)
    if masks:
        sr = frame.screen_rect
        sx, sy = g.shape[1] / sr.w, g.shape[0] / sr.h
        for m in masks:
            i = m.intersect(sr)
            if i:
                x0, y0 = int((i.x - sr.x) * sx), int((i.y - sr.y) * sy)
                x1, y1 = int(np.ceil((i.x + i.w - sr.x) * sx)), int(np.ceil((i.y + i.h - sr.y) * sy))
                g[y0:y1, x0:x1] = 0
    return g


def diff(a: np.ndarray, b: np.ndarray, pix_delta: int = 18) -> float:
    """Number of thumbnail pixels that changed noticeably.

    (Mean abs diff misses small-but-important changes like a checkbox or a short status text:
    they get averaged away over the whole window. Screenshots are noise-free, so counting works.)
    """
    if a.shape != b.shape:
        return 1e9  # window resized -> definitely changed
    return float(np.count_nonzero(cv2.absdiff(a, b) > pix_delta))


@dataclass
class WaitResult:
    changed: bool
    settled: bool
    elapsed_ms: float
    frame: Frame | None  # last (settled) frame, reusable for perception


def wait_change_and_settle(
    grab: Callable[[], Frame],
    baseline: np.ndarray | None,
    *,
    change_timeout_s: float = 1.5,
    settle_ms: float = 120,
    poll_ms: float = 30,
    threshold: float = 2,
    max_total_s: float = 4.0,
    masks: list[Rect] | None = None,
) -> WaitResult:
    """Phase 1: wait until screen differs from baseline (or timeout -> changed=False).
    Phase 2: wait until it stays unchanged for settle_ms (or max_total_s).
    """
    t0 = time.monotonic()
    poll = poll_ms / 1000
    changed = baseline is None
    last = grab()
    last_t = thumb(last, masks)
    if not changed:
        while True:
            if diff(baseline, last_t) > threshold:
                changed = True
                break
            if time.monotonic() - t0 > change_timeout_s:
                return WaitResult(False, True, (time.monotonic() - t0) * 1000, last)
            time.sleep(poll)
            last = grab()
            last_t = thumb(last, masks)
    stable_since = time.monotonic()
    first_change = stable_since
    ref_t = None
    small_streak = 0
    small_limit = max(threshold + 1.0, 0.04 * last_t.size)
    while True:
        now = time.monotonic()
        if (now - stable_since) * 1000 >= settle_ms:
            return WaitResult(changed, True, (now - t0) * 1000, last)
        if now - t0 > max_total_s:
            return WaitResult(changed, False, (now - t0) * 1000, last)
        time.sleep(poll)
        cur = grab()
        cur_t = thumb(cur, masks)
        d = diff(last_t, cur_t)
        if d > threshold:
            stable_since = time.monotonic()
            if d <= small_limit:
                small_streak += 1
            else:
                small_streak = 0
                ref_t = cur_t
            if (now - first_change) >= 0.45 and small_streak >= 8:
                if ref_t is None or diff(ref_t, cur_t) <= small_limit * 1.5:
                    return WaitResult(changed, True, (now - t0) * 1000, cur)
            if ref_t is None and (now - first_change) >= 0.25:
                ref_t = cur_t
        last, last_t = cur, cur_t
