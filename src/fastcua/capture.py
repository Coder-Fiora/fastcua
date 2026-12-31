"""Fast screen capture (mss → CoreGraphics) with active-window cropping.

mss reports monitors in screen points but returns images at native pixel resolution,
so px_per_pt is derived per capture (handles Retina and mixed-DPI multi-monitor).
"""
from __future__ import annotations

import ctypes
import os
import threading
import time

import numpy as np

from .geometry import Frame, Rect

_tls = threading.local()
_sck_retry_after = 0.0


def _sct():
    s = getattr(_tls, "sct", None)
    if s is None:
        import mss
        factory = getattr(mss, "MSS", None) or mss.mss
        s = factory()  # not thread-safe -> one per thread
        _tls.sct = s
    return s


def _sck_enabled() -> bool:
    return os.environ.get("FASTCUA_USE_SCK", "1").strip().lower() not in ("0", "false", "no", "off")


def start_sck(max_fps: int = 30) -> bool:
    """Start background ScreenCaptureKit streaming frame cache (non-blocking)."""
    global _sck_retry_after
    if not _sck_enabled():
        return False
    now = time.monotonic()
    if now < _sck_retry_after:
        return False
    from ._native import load_native
    lib = load_native()
    if lib is None:
        return False
    seq = ctypes.c_uint64(0)
    st = lib.fc_sck_status(ctypes.byref(seq), None)
    if st in (1, 2):
        return True
    rc = lib.fc_sck_start(int(max_fps))
    if rc < 0:
        _sck_retry_after = now + 5.0
        return False
    return True


def stop_sck() -> None:
    from ._native import load_native
    lib = load_native()
    if lib is not None:
        lib.fc_sck_stop()


def sck_status() -> tuple[int, int]:
    from ._native import load_native
    lib = load_native()
    if lib is None:
        return 0, 0
    seq = ctypes.c_uint64(0)
    st = lib.fc_sck_status(ctypes.byref(seq), None)
    return int(st), int(seq.value)


def _try_sck_capture(r: Rect) -> Frame | None:
    global _sck_retry_after
    if not _sck_enabled():
        return None
    from ._native import load_native
    lib = load_native()
    if lib is None:
        return None
    seq = ctypes.c_uint64(0)
    st = lib.fc_sck_status(ctypes.byref(seq), None)
    if st == -1:
        _sck_retry_after = max(_sck_retry_after, time.monotonic() + 5.0)
        return None
    if st != 2 or seq.value == 0:
        return None
    est_bytes = max(4096, int(round(r.w + 2)) * int(round(r.h + 2)) * 12)
    buf = np.empty(est_bytes, dtype=np.uint8)
    ow, oh = ctypes.c_int(), ctypes.c_int()
    ox, oy = ctypes.c_double(), ctypes.c_double()
    sx, sy = ctypes.c_double(), ctypes.c_double()
    rc = lib.fc_sck_grab_rgb(
        float(r.x), float(r.y), float(r.w), float(r.h),
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), buf.size,
        ctypes.byref(ow), ctypes.byref(oh), ctypes.byref(ox), ctypes.byref(oy),
        ctypes.byref(sx), ctypes.byref(sy), ctypes.byref(seq),
    )
    if rc == -2 and ow.value > 0 and oh.value > 0:
        need = int(ow.value) * int(oh.value) * 3
        buf = np.empty(need, dtype=np.uint8)
        rc = lib.fc_sck_grab_rgb(
            float(r.x), float(r.y), float(r.w), float(r.h),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), buf.size,
            ctypes.byref(ow), ctypes.byref(oh), ctypes.byref(ox), ctypes.byref(oy),
            ctypes.byref(sx), ctypes.byref(sy), ctypes.byref(seq),
        )
    if rc != 0 or ow.value <= 0 or oh.value <= 0:
        return None
    nbytes = int(ow.value) * int(oh.value) * 3
    rgb = buf[:nbytes].reshape(int(oh.value), int(ow.value), 3)
    return Frame(rgb, ox.value, oy.value, sx.value, px_per_pt_y=sy.value)


class ScreenLockedError(RuntimeError):
    """Raised immediately when macOS screen is locked / display has no active surface."""


def is_screen_locked() -> bool:
    """Return True when the macOS user session is locked (loginwindow active)."""
    try:
        import Quartz
        d = Quartz.CGSessionCopyCurrentDictionary()
        return bool(d and d.get("CGSSessionScreenIsLocked", False))
    except Exception:
        return False


def monitors() -> list[Rect]:
    return [Rect(m["left"], m["top"], m["width"], m["height"]) for m in _sct().monitors[1:]]


def virtual_screen() -> Rect:
    m = _sct().monitors[0]
    return Rect(m["left"], m["top"], m["width"], m["height"])


def capture(region: Rect | None = None) -> Frame:
    """Capture a region in screen points (default: whole virtual screen)."""
    if is_screen_locked():
        raise ScreenLockedError("macOS screen is locked (CGSSessionScreenIsLocked); unlock display first")
    r = region or virtual_screen()
    if r.w <= 0 or r.h <= 0:
        raise ScreenLockedError("no active display bounds reported (display asleep or locked)")
    fr = _try_sck_capture(r)
    if fr is not None:
        return fr
    mon = {"left": int(round(r.x)), "top": int(round(r.y)),
           "width": max(1, int(round(r.w))), "height": max(1, int(round(r.h)))}
    shot = _sct().grab(mon)
    arr = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
    rgb = arr[:, :, 2::-1].copy()  # BGRA -> RGB
    px_per_pt = shot.width / mon["width"]
    return Frame(rgb, mon["left"], mon["top"], px_per_pt)


def capture_fast_thumb(region: Rect, target_w: int = 192, masks: list[Rect] | None = None):
    """Ultra-fast thumbnail grab for settle polling without copying full RGB pixels.

    Returns (thumb_gray, seq_or_None, materialize_frame_fn).
    """
    if is_screen_locked():
        raise ScreenLockedError("macOS screen is locked (CGSSessionScreenIsLocked); unlock display first")
    if r := region:
        if r.w <= 0 or r.h <= 0:
            raise ScreenLockedError("no active display bounds reported (display asleep or locked)")

    def _apply_masks(g: np.ndarray, sr: Rect) -> np.ndarray:
        if not masks or sr.w <= 0 or sr.h <= 0:
            return g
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

    # Fast path 1: SCStream C thumbnail (~0.08ms)
    if _sck_enabled():
        from ._native import load_native
        lib = load_native()
        if lib is not None:
            seq = ctypes.c_uint64(0)
            st = lib.fc_sck_status(ctypes.byref(seq), None)
            if st == 2 and seq.value > 0:
                tw, th = ctypes.c_int(), ctypes.c_int()
                tbuf = np.empty(max(4096, target_w * target_w * 2), dtype=np.uint8)
                rc = lib.fc_sck_grab_thumb(
                    float(region.x), float(region.y), float(region.w), float(region.h),
                    int(target_w), tbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), tbuf.size,
                    ctypes.byref(tw), ctypes.byref(th), ctypes.byref(seq),
                )
                if rc == -2 and tw.value > 0 and th.value > 0:
                    tbuf = np.empty(int(tw.value) * int(th.value), dtype=np.uint8)
                    rc = lib.fc_sck_grab_thumb(
                        float(region.x), float(region.y), float(region.w), float(region.h),
                        int(target_w), tbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), tbuf.size,
                        ctypes.byref(tw), ctypes.byref(th), ctypes.byref(seq),
                    )
                if rc == 0 and tw.value > 0 and th.value > 0:
                    g = tbuf[:int(tw.value) * int(th.value)].reshape(int(th.value), int(tw.value))
                    return _apply_masks(g, region), int(seq.value), (lambda reg=region: capture(reg))

    # Fast path 2: mss grab with zero full-frame BGRA->RGB copy during polling
    import cv2
    mon = {"left": int(round(region.x)), "top": int(round(region.y)),
           "width": max(1, int(round(region.w))), "height": max(1, int(round(region.h)))}
    shot = _sct().grab(mon)
    arr = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
    h, w = shot.height, shot.width
    if w > target_w:
        f = target_w / w
        tw, th = max(1, int(w * f)), max(1, int(h * f))
        # Downsample directly on the green channel view (zero full-frame copy)
        g = cv2.resize(arr[:, :, 1], (tw, th), interpolation=cv2.INTER_NEAREST)
    else:
        g = arr[:, :, 1].copy()
    sr = Rect(mon["left"], mon["top"], mon["width"], mon["height"])
    g = _apply_masks(g, sr)

    def _materialize(s=shot, m=mon) -> Frame:
        a = np.frombuffer(s.raw, dtype=np.uint8).reshape(s.height, s.width, 4)
        return Frame(a[:, :, 2::-1].copy(), m["left"], m["top"], s.width / m["width"])

    return g, None, _materialize


def _union_rect(a: Rect, b: Rect) -> Rect:
    x1, y1 = min(a.x, b.x), min(a.y, b.y)
    x2, y2 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
    return Rect(x1, y1, x2 - x1, y2 - y1)


def frontmost_window() -> tuple[Rect | None, dict]:
    """Bounds (screen points) + app info of the active frontmost app's top window.

    Pumps CFRunLoop briefly (0ms timeout) so NSWorkspace.frontmostApplication() stays fresh even inside
    daemon/CLI processes, then matches its top window (plus any open popup menu / floating panel) via CGWindowList.
    """
    import CoreFoundation as CF
    import Quartz
    from AppKit import NSRunningApplication, NSWorkspace

    CF.CFRunLoopRunInMode(CF.kCFRunLoopDefaultMode, 0.0, False)
    front_app = NSWorkspace.sharedWorkspace().frontmostApplication()
    front_pid = int(front_app.processIdentifier()) if front_app is not None else 0
    front_name = str(front_app.localizedName() or "") if front_app is not None else ""
    front_bundle = str(front_app.bundleIdentifier() or "") if front_app is not None else ""

    # Cross-check live focused app via system-wide AX to avoid stale NSWorkspace cache in daemon threads.
    try:
        import ApplicationServices as AS
        if bool(AS.AXIsProcessTrusted()):
            sys_el = AS.AXUIElementCreateSystemWide()
            AS.AXUIElementSetMessagingTimeout(sys_el, 0.05)
            err_app, ax_app = AS.AXUIElementCopyAttributeValue(sys_el, "AXFocusedApplication", None)
            if err_app == 0 and ax_app is not None:
                err_pid, ax_pid = AS.AXUIElementGetPid(ax_app, None)
                if err_pid == 0 and ax_pid and int(ax_pid) > 0 and int(ax_pid) != front_pid:
                    ra_ax = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(ax_pid))
                    if ra_ax is not None:
                        front_app = ra_ax
                        front_pid = int(ax_pid)
                        front_name = str(ra_ax.localizedName() or "")
                        front_bundle = str(ra_ax.bundleIdentifier() or "")
    except Exception:
        pass

    if is_screen_locked():
        return None, {"pid": front_pid, "app": front_name or "loginwindow",
                      "bundle": front_bundle or "com.apple.loginwindow", "window_title": "", "locked": True}

    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    ) or []

    first_any: tuple[Rect, dict] | None = None
    front_primary: tuple[Rect, dict] | None = None
    front_panel: tuple[Rect, dict] | None = None
    front_extras: list[Rect] = []

    for w in wins:  # front-to-back order
        layer = int(w.get("kCGWindowLayer", 0))
        if float(w.get("kCGWindowAlpha", 1.0)) <= 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        rect = Rect(float(b.get("X", 0)), float(b.get("Y", 0)), float(b.get("Width", 0)), float(b.get("Height", 0)))
        if rect.w < 40 or rect.h < 40:
            continue
        pid = int(w.get("kCGWindowOwnerPID") or 0)
        if front_pid and pid == front_pid:
            if layer == 0 and front_primary is None:
                front_primary = (rect, {
                    "pid": pid,
                    "app": str(front_name or w.get("kCGWindowOwnerName") or ""),
                    "bundle": front_bundle,
                    "window_title": str(w.get("kCGWindowName") or ""),
                })
            elif layer in (3, 8, 101) and float(w.get("kCGWindowAlpha", 1.0)) >= 0.35 and not (rect.y <= 1 and rect.y + rect.h <= 40):
                front_extras.append(rect)
                if layer in (3, 8) and front_panel is None:
                    front_panel = (rect, {
                        "pid": pid,
                        "app": str(front_name or w.get("kCGWindowOwnerName") or ""),
                        "bundle": front_bundle,
                        "window_title": str(w.get("kCGWindowName") or ""),
                    })
        elif layer == 0 and first_any is None:
            ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid) if pid else None
            app_name = str((ra.localizedName() if ra else None) or w.get("kCGWindowOwnerName") or "")
            bundle = str((ra.bundleIdentifier() if ra else None) or "")
            first_any = (rect, {"pid": pid, "app": app_name, "bundle": bundle, "window_title": str(w.get("kCGWindowName") or "")})

    chosen = front_primary or front_panel
    if chosen is not None:
        rect, info = chosen
        for er in front_extras:
            if er.intersect(rect.expand(420)) is not None:
                rect = _union_rect(rect, er)
        return rect, info

    if front_app is not None:
        return None, {"pid": front_pid, "app": front_name, "bundle": front_bundle, "window_title": ""}
    if first_any is not None:
        return first_any
    return None, {}


def capture_active_window(margin: float = 0) -> tuple[Frame, dict]:
    """Capture only the active window (falls back to the monitor under it / whole screen)."""
    if is_screen_locked():
        raise ScreenLockedError("macOS screen is locked (CGSSessionScreenIsLocked); unlock display first")
    rect, info = frontmost_window()
    if rect is None:
        return capture(), info
    rect = rect.expand(margin)
    vs = virtual_screen()
    clipped = rect.intersect(vs) or vs
    info["window_rect"] = clipped
    return capture(clipped), info
