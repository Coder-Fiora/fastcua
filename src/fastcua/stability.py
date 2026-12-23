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
    img = frame.image
    if img.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    h, w = img.shape[:2]
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 1:
        g = img[:, :, 0]
    elif img.shape[2] == 4:
        g = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif img.shape[2] == 3:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        g = np.asarray(img[..., 0], dtype=np.uint8)
    f = THUMB_W / w if w > THUMB_W else 1.0
    if f != 1.0:
        g = cv2.resize(g, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_NEAREST)
    elif masks and (g is img or g.base is img):
        g = g.copy()
    if masks:
        sr = frame.screen_rect
        if sr.w > 0 and sr.h > 0:
            sx, sy = g.shape[1] / sr.w, g.shape[0] / sr.h
            for m in masks:
                i = m.intersect(sr)
                if i:
                    x0 = max(0, int((i.x - sr.x) * sx))
                    y0 = max(0, int((i.y - sr.y) * sy))
                    x1 = min(g.shape[1], int(np.ceil((i.x + i.w - sr.x) * sx)))
                    y1 = min(g.shape[0], int(np.ceil((i.y + i.h - sr.y) * sy)))
                    if x1 > x0 and y1 > y0:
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
    fast_thumb: Callable[[], tuple[np.ndarray, int | None, Callable[[], Frame]]] | None = None,
) -> WaitResult:
    """Phase 1: wait until screen differs from baseline (or timeout -> changed=False).
    Phase 2: wait until it stays unchanged for settle_ms (or max_total_s).

    When `fast_thumb` is provided, polling skips full-frame RGB copies and materializes
    only the final settled frame.
    """
    from .capture import ScreenLockedError
    from .safety import Aborted

    t0 = time.monotonic()
    poll = poll_ms / 1000
    phase1_timeout = min(change_timeout_s, max_total_s)
    changed = baseline is None

    def _sample():
        if fast_thumb is not None:
            t_arr, seq, mat = fast_thumb()
            return t_arr, seq, None, mat
        fr = grab()
        return thumb(fr, masks), None, fr, None

    def _finalize(fr: Frame | None, mat: Callable[[], Frame] | None) -> Frame | None:
        if fr is not None:
            return fr
        if mat is not None:
            return mat()
        return None

    init_deadline = t0 + min(0.15, max(0.0, phase1_timeout))
    while True:
        try:
            last_t, last_seq, last_f, last_mat = _sample()
            break
        except (ScreenLockedError, Aborted):
            raise
        except Exception:
            if time.monotonic() >= init_deadline:
                raise
            time.sleep(min(poll, max(0.005, init_deadline - time.monotonic())))

    if not changed:
        while True:
            if diff(baseline, last_t) > threshold:
                changed = True
                break
            elapsed = time.monotonic() - t0
            if elapsed >= phase1_timeout:
                return WaitResult(False, change_timeout_s <= max_total_s, elapsed * 1000, _finalize(last_f, last_mat))
            sleep_s = min(poll, max(0.0, phase1_timeout - elapsed))
            if sleep_s > 0:
                time.sleep(sleep_s)
            try:
                cur_t, cur_seq, cur_f, cur_mat = _sample()
            except (ScreenLockedError, Aborted):
                raise
            except Exception:
                continue
            if cur_seq is not None and last_seq is not None and cur_seq == last_seq:
                continue
            last_t, last_seq, last_f, last_mat = cur_t, cur_seq, cur_f, cur_mat

    stable_since = time.monotonic()
    first_change = stable_since
    ref_t = None
    small_streak = 0
    small_limit = max(threshold + 1.0, 0.04 * last_t.size)
    while True:
        now = time.monotonic()
        if (now - stable_since) * 1000 >= settle_ms:
            return WaitResult(changed, True, (now - t0) * 1000, _finalize(last_f, last_mat))
        rem = max_total_s - (now - t0)
        if rem <= 0:
            return WaitResult(changed, False, (now - t0) * 1000, _finalize(last_f, last_mat))
        time.sleep(min(poll, rem))
        try:
            cur_t, cur_seq, cur_f, cur_mat = _sample()
        except (ScreenLockedError, Aborted):
            raise
        except Exception:
            # Don't credit failed captures as quiet settle time.
            stable_since = time.monotonic()
            continue
        if cur_seq is not None and last_seq is not None and cur_seq == last_seq:
            continue  # SCStream confirmed identical display frame
        d = diff(last_t, cur_t)
        if d > threshold:
            stable_since = time.monotonic()
            if d <= small_limit:
                small_streak += 1
            else:
                small_streak = 0
                ref_t = cur_t
            if (now - first_change) >= 0.28 and small_streak >= 5:
                if ref_t is None or diff(ref_t, cur_t) <= small_limit * 1.5:
                    return WaitResult(changed, True, (now - t0) * 1000, _finalize(cur_f, cur_mat))
            if ref_t is None and (now - first_change) >= 0.18:
                ref_t = cur_t
        last_t, last_seq, last_f, last_mat = cur_t, cur_seq, cur_f, cur_mat
