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
    """Bounds (screen points) + app info of the active frontmost app's top window.

    Pumps CFRunLoop briefly (0ms timeout) so NSWorkspace.frontmostApplication() stays fresh even inside
    daemon/CLI processes, then matches its top layer-0 window via CGWindowList. If the frontmost app has
    no window open yet (e.g. TextEdit/Preview before Cmd+N), still reports that app cleanly (rect=None).
    """
    import CoreFoundation as CF
    import Quartz
    from AppKit import NSRunningApplication, NSWorkspace

    CF.CFRunLoopRunInMode(CF.kCFRunLoopDefaultMode, 0.0, False)
    front_app = NSWorkspace.sharedWorkspace().frontmostApplication()
    front_pid = int(front_app.processIdentifier()) if front_app is not None else 0

    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    ) or []

    first_any: tuple[Rect, dict] | None = None
    for w in wins:  # front-to-back order
        if w.get("kCGWindowLayer", 0) != 0 or float(w.get("kCGWindowAlpha", 1.0)) <= 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        rect = Rect(float(b.get("X", 0)), float(b.get("Y", 0)), float(b.get("Width", 0)), float(b.get("Height", 0)))
        if rect.w < 100 or rect.h < 100:
            continue
        pid = int(w.get("kCGWindowOwnerPID") or 0)
        if front_pid and pid == front_pid:
            info = {
                "pid": pid,
                "app": str(front_app.localizedName() or w.get("kCGWindowOwnerName") or ""),
                "bundle": str(front_app.bundleIdentifier() or ""),
                "window_title": str(w.get("kCGWindowName") or ""),
            }
            return rect, info
        if first_any is None:
            ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid) if pid else None
            app_name = str((ra.localizedName() if ra else None) or w.get("kCGWindowOwnerName") or "")
            bundle = str((ra.bundleIdentifier() if ra else None) or "")
            first_any = (rect, {"pid": pid, "app": app_name, "bundle": bundle, "window_title": str(w.get("kCGWindowName") or "")})

    if front_app is not None:
        return None, {"pid": front_pid, "app": str(front_app.localizedName() or ""),
                      "bundle": str(front_app.bundleIdentifier() or ""), "window_title": ""}
    if first_any is not None:
        return first_any
    return None, {}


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
