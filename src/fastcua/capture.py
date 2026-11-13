"""Fast screen capture (mss → CoreGraphics) with active-window cropping.

mss reports monitors in screen points but returns images at native pixel resolution,
so px_per_pt is derived per capture (handles Retina and mixed-DPI multi-monitor).
"""
from __future__ import annotations

import threading

import numpy as np

from .geometry import Frame, Rect

_tls = threading.local()


def _sct():
    s = getattr(_tls, "sct", None)
    if s is None:
        import mss
        s = mss.mss()  # not thread-safe -> one per thread
        _tls.sct = s
    return s


def monitors() -> list[Rect]:
    return [Rect(m["left"], m["top"], m["width"], m["height"]) for m in _sct().monitors[1:]]


def virtual_screen() -> Rect:
    m = _sct().monitors[0]
    return Rect(m["left"], m["top"], m["width"], m["height"])


def capture(region: Rect | None = None) -> Frame:
    """Capture a region in screen points (default: whole virtual screen)."""
    r = region or virtual_screen()
    mon = {"left": int(round(r.x)), "top": int(round(r.y)),
           "width": max(1, int(round(r.w))), "height": max(1, int(round(r.h)))}
    shot = _sct().grab(mon)
    arr = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
    rgb = arr[:, :, 2::-1].copy()  # BGRA -> RGB
    px_per_pt = shot.width / mon["width"]
    return Frame(rgb, mon["left"], mon["top"], px_per_pt)


def frontmost_window() -> tuple[Rect | None, dict]:
    """Bounds (screen points) of the frontmost app's main on-screen window via CGWindowList.

    Does not require Accessibility permission. Returns (rect, info).
    """
    import Quartz
    from AppKit import NSWorkspace

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return None, {}
    pid = app.processIdentifier()
    info = {"pid": pid, "app": str(app.localizedName() or ""), "bundle": str(app.bundleIdentifier() or "")}
    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    ) or []
    best, best_area = None, 0.0
    for w in wins:  # front-to-back order
        if w.get("kCGWindowOwnerPID") != pid or w.get("kCGWindowLayer", 0) != 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        rect = Rect(float(b.get("X", 0)), float(b.get("Y", 0)), float(b.get("Width", 0)), float(b.get("Height", 0)))
        area = rect.w * rect.h
        if area < 100 * 100:
            continue
        best, best_area = rect, area
        info["window_title"] = str(w.get("kCGWindowName") or "")
        break  # first (front-most) sizable window
    return best, info


def capture_active_window(margin: float = 0) -> tuple[Frame, dict]:
    """Capture only the active window (falls back to the monitor under it / whole screen)."""
    rect, info = frontmost_window()
    if rect is None:
        return capture(), info
    rect = rect.expand(margin)
    vs = virtual_screen()
    clipped = rect.intersect(vs) or vs
    info["window_rect"] = clipped
    return capture(clipped), info
