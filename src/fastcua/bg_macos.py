"""Non-intrusive native macOS app background control (`CGEventPostToPid`) + per-window capture + VirtualDisplay.

Allows FastCUA to send mouse/keyboard events directly to a target application PID without
moving the user's physical mouse cursor or stealing focus, and to capture that window even
when covered by other windows via `CGWindowListCreateImage`.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .actions import KEYCODES, MAGIC, MODS
from .geometry import Frame, Rect
from .session import WindowImageUnavailable


@dataclass
class WindowInfo:
    window_id: int
    pid: int
    owner: str
    title: str
    bounds: Rect
    on_screen: bool = True
    only_window: bool = False


def _ax_bounds(window) -> Rect | None:
    from . import ax
    return ax._point_size_from(ax._attr(window, "AXPosition"), ax._attr(window, "AXSize"))


def _bound_ax_window(pid: int, info: WindowInfo):
    """Resolve a single AX root. Never fall back to the app or its focused window."""
    from . import ax
    if not ax.is_trusted():
        return None
    wins = ax._attr(ax.app_element(pid), "AXWindows")
    if not ax._is_seq(wins):
        return None
    candidates = []
    for win in wins:
        number = ax._attr(win, "AXWindowNumber")
        if number is not None:
            if number == info.window_id:
                return win
            continue
        candidates.append(win)
    # Most apps do not expose AXWindowNumber. Prefer a unique geometry match,
    # then an unambiguous title when Stage Manager has scaled the CG bounds.
    b = info.bounds
    matches = []
    for win in candidates:
        r = _ax_bounds(win)
        if r and max(abs(r.x - b.x), abs(r.y - b.y), abs(r.w - b.w), abs(r.h - b.h)) <= 2:
            matches.append(win)
    if len(matches) == 1:
        return matches[0]
    if info.title:
        titled = [w for w in (matches or candidates) if ax._attr(w, "AXTitle") == info.title]
        if len(titled) == 1:
            return titled[0]
    if info.only_window and len(wins) == len(candidates) == 1 and min(b.w, b.h) < 60:
        return candidates[0]
    return None


def _is_thumbnail(info: WindowInfo) -> bool:
    # Stage Manager can expose a 39x102 thumbnail for a 230x408 AX window.
    b = info.bounds
    if min(b.w, b.h) >= 60:
        return False
    win = _bound_ax_window(info.pid, info)
    r = _ax_bounds(win) if win is not None else None
    return r is None or abs(r.w - b.w) > 2 or abs(r.h - b.h) > 2


class PidInput:
    """CoreGraphics input dispatcher targeting a specific PID via `CGEventPostToPid`.

    Unlike `Input` (which posts to `kCGHIDEventTap` and moves the physical cursor),
    `PidInput` injects events directly into the target process's event queue.
    """

    def __init__(self, pid: int, click_hold_ms: float = 12.0, on_inject=None, before_post=None) -> None:
        import Quartz as Q
        self.pid = int(pid)
        self.hold = click_hold_ms / 1000.0
        self.on_inject = on_inject or (lambda: None)
        self._before_post = before_post
        self._src = Q.CGEventSourceCreate(Q.kCGEventSourceStateHIDSystemState)

    def _guard(self) -> None:
        if self._before_post is not None:
            self._before_post()

    def _post(self, ev) -> None:
        import Quartz as Q
        Q.CGEventSetIntegerValueField(ev, Q.kCGEventSourceUserData, MAGIC)
        Q.CGEventPostToPid(self.pid, ev)
        self.on_inject()

    def move(self, x: float, y: float) -> None:
        self._guard()
        import Quartz as Q
        ev = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventMouseMoved, (float(x), float(y)), Q.kCGMouseButtonLeft)
        self._post(ev)

    def click(self, x: float, y: float, button: str = "left", count: int = 1) -> None:
        self._guard()
        import Quartz as Q
        if button == "right":
            down_t, up_t, btn = Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight
        else:
            down_t, up_t, btn = Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft
        ev_m = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventMouseMoved, (float(x), float(y)), Q.kCGMouseButtonLeft)
        self._post(ev_m)
        for i in range(1, count + 1):
            self._guard()
            d = Q.CGEventCreateMouseEvent(self._src, down_t, (float(x), float(y)), btn)
            Q.CGEventSetIntegerValueField(d, Q.kCGMouseEventClickState, i)
            self._post(d)
            if self.hold > 0:
                time.sleep(self.hold)
            u = Q.CGEventCreateMouseEvent(self._src, up_t, (float(x), float(y)), btn)
            Q.CGEventSetIntegerValueField(u, Q.kCGMouseEventClickState, i)
            self._post(u)
            if i < count and self.hold > 0:
                time.sleep(self.hold)

    def scroll(self, x: float, y: float, dy: int = -5, dx: int = 0) -> None:
        self._guard()
        import Quartz as Q
        ev_m = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventMouseMoved, (float(x), float(y)), Q.kCGMouseButtonLeft)
        self._post(ev_m)
        ev = Q.CGEventCreateScrollWheelEvent(self._src, Q.kCGScrollEventUnitLine, 2, int(dy), int(dx))
        Q.CGEventSetLocation(ev, (float(x), float(y)))
        self._post(ev)

    def drag(self, x1: float, y1: float, x2: float, y2: float, duration_ms: float = 180.0, steps: int = 12) -> None:
        self._guard()
        import Quartz as Q
        n = max(2, int(steps))
        step_sleep = max(0.002, (float(duration_ms) / 1000.0) / n)
        ev_m = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventMouseMoved, (float(x1), float(y1)), Q.kCGMouseButtonLeft)
        self._post(ev_m)
        d = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseDown, (float(x1), float(y1)), Q.kCGMouseButtonLeft)
        self._post(d)
        time.sleep(max(0.01, self.hold))
        for i in range(1, n):
            t = i / n
            xi = x1 + (x2 - x1) * t
            yi = y1 + (y2 - y1) * t
            m = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseDragged, (float(xi), float(yi)), Q.kCGMouseButtonLeft)
            self._post(m)
            time.sleep(step_sleep)
        m_end = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseDragged, (float(x2), float(y2)), Q.kCGMouseButtonLeft)
        self._post(m_end)
        time.sleep(max(0.005, self.hold))
        u = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseUp, (float(x2), float(y2)), Q.kCGMouseButtonLeft)
        self._post(u)

    def _key(self, code: int, down: bool, flags: int = 0) -> None:
        import Quartz as Q
        ev = Q.CGEventCreateKeyboardEvent(self._src, code, down)
        Q.CGEventSetFlags(ev, flags)
        self._post(ev)

    def hotkey(self, *keys: str) -> None:
        self._guard()
        cleaned = tuple(k.lower().strip() for k in keys if k and k.strip())
        if not cleaned:
            raise ValueError("hotkey requires at least one key")
        flags, mod_codes, main = 0, [], []
        for k in cleaned:
            if k in MODS:
                f, c = MODS[k]
                flags |= f
                mod_codes.append(c)
            else:
                main.append(k)
        for k in main:
            if k not in KEYCODES:
                raise ValueError(f"unknown key {k!r}")
        for c in mod_codes:
            self._key(c, True, flags)
        for k in main:
            self._key(KEYCODES[k], True, flags)
            self._key(KEYCODES[k], False, flags)
        for c in reversed(mod_codes):
            self._key(c, False, 0)

    def type_unicode(self, text: str, chunk: int = 1) -> None:
        import Quartz as Q
        for i in range(0, len(text), chunk):
            self._guard()
            part = text[i:i + chunk]
            n = len(part.encode("utf-16-le")) // 2
            for down in (True, False):
                ev = Q.CGEventCreateKeyboardEvent(self._src, 0, down)
                Q.CGEventKeyboardSetUnicodeString(ev, n, part)
                self._post(ev)
            time.sleep(0.001)

    def type_text(self, text: str, paste_threshold: int = 24) -> str:
        # Never touch the user's global clipboard in background PID mode.
        parts = text.split("\n")
        for idx, part in enumerate(parts):
            if part:
                self.type_unicode(part, chunk=4)
            if idx < len(parts) - 1:
                self.hotkey("return")
        return "pid-unicode"


def _installed_app(workspace, name: str) -> tuple[str, str | None]:
    """Resolve an exact alias or bundle ID to a launch name and bundle identifier."""
    from .realtime import _APP_ALIASES

    canonical = dict(_APP_ALIASES).get(name.casefold(), name)
    lookup = getattr(workspace, "fullPathForApplication_", None)
    if not callable(lookup):
        return canonical, None
    path = lookup(canonical)
    if not isinstance(path, str) and canonical != name:
        path = lookup(name)
    if not isinstance(path, str) and "." in name:
        url = workspace.URLForApplicationWithBundleIdentifier_(name)
        path = url.path() if url else None
    if isinstance(path, str):
        from Foundation import NSBundle
        bundle = NSBundle.bundleWithPath_(path)
        if bundle and bundle.bundleIdentifier():
            return canonical, str(bundle.bundleIdentifier())
    return canonical, None


def resolve_app_pid(app_name: str, *, launch: bool = True, timeout_s: float = 8.0) -> int:
    """Resolve the process independently of when its first window appears."""
    import AppKit

    name = app_name.strip()
    if name.casefold().endswith(".app"):
        name = name[:-4].strip()
    if not name:
        raise ValueError("app_name must be non-empty")

    ws = AppKit.NSWorkspace.sharedWorkspace()
    canonical, bundle_id = _installed_app(ws, name)
    names = {name.casefold(), canonical.casefold()}
    running_app = getattr(AppKit, "NSRunningApplication", None)

    def _norm(val: str) -> str:
        return val.strip().casefold().removesuffix(".app")

    def _find() -> int | None:
        # A daemon worker has no AppKit run loop to refresh runningApplications().
        # Query the bundle each time, including immediately after open -g.
        by_bundle = bool(bundle_id and running_app is not None)
        apps = (running_app.runningApplicationsWithBundleIdentifier_(bundle_id)
                if by_bundle else ws.runningApplications())
        matches_by_pid: dict[int, tuple[int, str]] = {}
        for ra in apps or ():
            if getattr(ra, "isTerminated", lambda: False)():
                continue
            bundle = _norm(str(ra.bundleIdentifier() or ""))
            loc = _norm(str(ra.localizedName() or ""))
            exe = ""
            try:
                u = ra.executableURL()
                exe = _norm(str(u.lastPathComponent() or "")) if u else ""
            except Exception:
                pass
            policy = 0
            try:
                ap_fn = getattr(ra, "activationPolicy", None)
                if callable(ap_fn):
                    policy = int(ap_fn())
            except Exception:
                policy = 0
            pid_val = int(ra.processIdentifier())
            if pid_val <= 0:
                continue
            if by_bundle:
                if str(ra.bundleIdentifier() or "").casefold() != bundle_id.casefold():
                    continue
                bonus = 4
            else:
                bonus = max((weight for txt, weight in ((bundle, 4), (loc, 3), (exe, 1))
                             if txt in names), default=0)
                if not bonus:
                    continue
            score = 20 + bonus - (2 if policy == 2 else 0)
            label = str(ra.localizedName() or ra.bundleIdentifier() or pid_val)
            matches_by_pid[pid_val] = (score, label)
        if not matches_by_pid:
            return None
        top_score = max(sc for sc, _ in matches_by_pid.values())
        top_pids = [(pid_val, lbl) for pid_val, (sc, lbl) in matches_by_pid.items() if sc == top_score]
        if len(top_pids) > 1:
            desc = ", ".join(f"{lbl}(pid={p})" for p, lbl in top_pids)
            raise ValueError(f"Ambiguous application match for {app_name!r}: {desc}")
        return top_pids[0][0]

    pid = _find()
    if pid is not None or not launch:
        if pid is None:
            raise RuntimeError(f"Application {app_name!r} is not running")
        return pid

    target = ["-b", bundle_id] if bundle_id else ["-a", canonical]
    result = subprocess.run(["open", "-g", *target], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(f"Could not launch {app_name!r}: {result.stderr.strip() or result.returncode}")
    deadline = time.monotonic() + timeout_s
    while True:
        pid = _find()
        if pid is not None:
            return pid
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Application {app_name!r} did not register a running process within {timeout_s:g}s")
        time.sleep(min(remaining, 0.1))


def window_info_for_pid(pid: int, *, prefer_frontmost: bool = False) -> WindowInfo | None:
    """Find a window for `pid` (frontmost on-screen if requested, else largest across occluded/background)."""
    import Quartz as Q
    if prefer_frontmost:
        on_opts = Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements
        on_wins = Q.CGWindowListCopyWindowInfo(on_opts, Q.kCGNullWindowID) or []
        for w in on_wins:
            if int(w.get("kCGWindowOwnerPID") or 0) != int(pid):
                continue
            if int(w.get("kCGWindowLayer", 0)) != 0:
                continue
            wid = int(w.get("kCGWindowNumber") or 0)
            if wid <= 0:
                continue
            b = w.get("kCGWindowBounds") or {}
            ww = float(b.get("Width", 0))
            hh = float(b.get("Height", 0))
            if ww < 120 or hh < 120:
                continue
            return WindowInfo(
                window_id=wid,
                pid=int(pid),
                owner=str(w.get("kCGWindowOwnerName") or ""),
                title=str(w.get("kCGWindowName") or ""),
                bounds=Rect(float(b.get("X", 0)), float(b.get("Y", 0)), ww, hh),
            )
    opts = Q.kCGWindowListOptionAll | Q.kCGWindowListExcludeDesktopElements
    wins = Q.CGWindowListCopyWindowInfo(opts, Q.kCGNullWindowID) or []
    best: WindowInfo | None = None
    best_area = 0.0
    thumbnail = None
    for w in wins:
        if int(w.get("kCGWindowOwnerPID") or 0) != int(pid):
            continue
        if int(w.get("kCGWindowLayer", 0)) != 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        ww = float(b.get("Width", 0))
        hh = float(b.get("Height", 0))
        if min(ww, hh) <= 0 or max(ww, hh) < 60:
            continue
        if int(w.get("kCGWindowNumber") or 0) <= 0:
            continue
        area = ww * hh
        if min(ww, hh) < 60:
            # Retain the ID only for read-only AX inspection. Never aim at a thumbnail.
            if thumbnail is None or area > thumbnail.bounds.w * thumbnail.bounds.h:
                thumbnail = WindowInfo(int(w["kCGWindowNumber"]), int(pid),
                                       str(w.get("kCGWindowOwnerName") or ""),
                                       str(w.get("kCGWindowName") or ""),
                                       Rect(float(b.get("X", 0)), float(b.get("Y", 0)), ww, hh))
            continue
        if area > best_area:
            best_area = area
            best = WindowInfo(
                window_id=int(w.get("kCGWindowNumber") or 0),
                pid=int(pid),
                owner=str(w.get("kCGWindowOwnerName") or ""),
                title=str(w.get("kCGWindowName") or ""),
                bounds=Rect(float(b.get("X", 0)), float(b.get("Y", 0)), ww, hh),
            )
    return best or thumbnail


def windows_for_pid(pid: int) -> list[WindowInfo]:
    """List only the target application's normal windows in CG front-to-back order."""
    import Quartz as Q
    opts = Q.kCGWindowListOptionAll | Q.kCGWindowListExcludeDesktopElements
    wins = Q.CGWindowListCopyWindowInfo(opts, Q.kCGNullWindowID) or []
    app_windows = [w for w in wins if int(w.get("kCGWindowOwnerPID") or 0) == int(pid)
                   and int(w.get("kCGWindowLayer", 0)) == 0]
    results = []
    for w in app_windows:
        window_id = int(w.get("kCGWindowNumber") or 0)
        if window_id <= 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        ww = float(b.get("Width", 0))
        hh = float(b.get("Height", 0))
        if min(ww, hh) <= 0 or max(ww, hh) < 60:
            continue
        results.append(WindowInfo(
            window_id=window_id,
            pid=int(pid),
            owner=str(w.get("kCGWindowOwnerName") or ""),
            title=str(w.get("kCGWindowName") or ""),
            bounds=Rect(float(b.get("X", 0)), float(b.get("Y", 0)), ww, hh),
            on_screen=bool(w.get("kCGWindowIsOnscreen", False)),
            only_window=len(app_windows) == 1,
        ))
    return results


def window_info_by_id(pid: int, window_id: int) -> WindowInfo | None:
    return next((w for w in windows_for_pid(pid) if w.window_id == window_id), None)


def list_app_windows(app: str) -> list[dict]:
    pid = resolve_app_pid(app, launch=False)
    return [{"pid": win.pid, "window_id": win.window_id, "title": win.title,
             "on_screen": win.on_screen, "width": win.bounds.w, "height": win.bounds.h}
            for win in windows_for_pid(pid)]


def capture_window_by_id(window_id: int, bounds: Rect | None = None) -> Frame:
    """Capture a specific window's bitmap even when occluded by other windows."""
    import Quartz as Q
    cg_img = Q.CGWindowListCreateImage(
        Q.CGRectNull,
        Q.kCGWindowListOptionIncludingWindow,
        int(window_id),
        Q.kCGWindowImageBoundsIgnoreFraming,
    )
    if cg_img is None:
        raise WindowImageUnavailable(f"Window {window_id} has no image; check whether it is hidden or minimized")
    w = int(Q.CGImageGetWidth(cg_img))
    h = int(Q.CGImageGetHeight(cg_img))
    bpr = int(Q.CGImageGetBytesPerRow(cg_img))
    provider = Q.CGImageGetDataProvider(cg_img)
    data = Q.CGDataProviderCopyData(provider)
    buf = np.frombuffer(data, dtype=np.uint8)
    arr = buf.reshape((h, bpr // 4, 4))[:, :w, :]
    # CGImage on macOS is BGRA premultiplied -> convert to RGB matching Frame.image convention
    rgb = np.ascontiguousarray(arr[:, :, 2::-1])
    if bounds is not None and bounds.w > 0 and bounds.h > 0:
        sx = w / bounds.w
        sy = h / bounds.h
        return Frame(rgb, bounds.x, bounds.y, sx, time.monotonic(), sy)
    return Frame(rgb, 0.0, 0.0, 1.0, time.monotonic(), 1.0)


_CG_TIMEOUT_S = 1.0
_cg_slots = threading.BoundedSemaphore(2)
_cg_lock = threading.Lock()
_cg_slow: dict[tuple[int, int], float] = {}
_CG_RETRY_S = 5.0


def _capture_window_file(info: WindowInfo) -> Frame:
    """Bounded macOS fallback for a stalled CG call. Always require an explicit window ID."""
    import Quartz as Q
    from PIL import Image

    wid = info.window_id
    if wid <= 0 or not Q.CGPreflightScreenCaptureAccess():
        raise WindowImageUnavailable("Window capture unavailable; check Screen Recording permission")
    current = window_info_by_id(info.pid, wid)
    if current is None or not current.on_screen or current.bounds != info.bounds:
        raise WindowImageUnavailable(f"Window {wid} is hidden or changed during capture")
    try:
        with tempfile.TemporaryDirectory(prefix="fastcua-window-") as tmp:
            path = Path(tmp) / "window.png"
            subprocess.run(
                ["/usr/sbin/screencapture", "-x", "-o", "-l", str(wid), str(path)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                check=True, timeout=2.0,
            )
            with Image.open(path) as image:
                w, h = image.size
                b = current.bounds
                if min(w, h) <= 0 or abs(w / b.w - h / b.h) > 0.05:
                    raise WindowImageUnavailable(f"Window {wid} image dimensions changed")
                rgb = np.asarray(image.convert("RGB"))
    except (OSError, subprocess.SubprocessError) as exc:
        raise WindowImageUnavailable(f"Window {wid} has no image after capture timeout") from exc
    latest = window_info_by_id(info.pid, wid)
    if latest is None or not latest.on_screen or latest.bounds != b:
        raise WindowImageUnavailable(f"Window {wid} changed during capture")
    return Frame(rgb, b.x, b.y, w / b.w, time.monotonic(), h / b.h)


def _capture_pid_window(info: WindowInfo) -> Frame:
    if not getattr(info, "on_screen", True):
        from . import ax
        if ax.is_trusted():
            if ax._attr(ax.app_element(info.pid), "AXHidden"):
                raise WindowImageUnavailable(f"Window {info.window_id} is hidden")
            root = _bound_ax_window(info.pid, info)
            if root is not None and ax._attr(root, "AXMinimized"):
                raise WindowImageUnavailable(f"Window {info.window_id} is minimized")
    # CGWindowListCreateImage can block indefinitely even with permission.
    # Limit stranded native calls across sessions. A late result is never reused.
    # Skip a known-stalled native path briefly. The fallback revalidates the
    # window before and after every capture. No image is shared with observe.
    key = (info.pid, info.window_id)
    with _cg_lock:
        cooldown = _cg_slow.get(key, 0) > time.monotonic()
    if (cooldown and getattr(info, "on_screen", True)) or not _cg_slots.acquire(blocking=False):
        return _capture_window_file(info)
    result = Future()

    def capture() -> None:
        try:
            result.set_result(capture_window_by_id(info.window_id, info.bounds))
        except Exception as exc:
            result.set_exception(exc)
        finally:
            _cg_slots.release()

    try:
        threading.Thread(target=capture, name="fc-pid-capture", daemon=True).start()
    except RuntimeError:
        _cg_slots.release()
        raise
    try:
        return result.result(timeout=_CG_TIMEOUT_S)
    except TimeoutError:
        with _cg_lock:
            if len(_cg_slow) >= 32:
                del _cg_slow[min(_cg_slow, key=_cg_slow.get)]
            _cg_slow[key] = time.monotonic() + _CG_RETRY_S
        return _capture_window_file(info)


def move_window_to_rect(pid: int, rect: Rect) -> bool:
    """Move & resize the primary window of `pid` to `rect` via Accessibility API."""
    try:
        import ApplicationServices as AS
        from . import ax
        if not ax.is_trusted():
            return False
        app_el = ax.app_element(pid)
        wins = ax._attr(app_el, "AXWindows")
        if not ax._is_seq(wins) or len(wins) == 0:
            return False
        win = wins[0]
        pos = AS.AXValueCreate(AS.kAXValueCGPointType, (float(rect.x), float(rect.y)))
        sz = AS.AXValueCreate(AS.kAXValueCGSizeType, (float(rect.w), float(rect.h)))
        if pos is None or sz is None:
            return False
        err_pos = AS.AXUIElementSetAttributeValue(win, "AXPosition", pos)
        err_sz = AS.AXUIElementSetAttributeValue(win, "AXSize", sz)
        return err_pos == 0 and err_sz == 0
    except Exception:
        return False


class VirtualDisplay:
    """Optional macOS `CGVirtualDisplay` wrapper to create an off-screen display for background apps."""

    def __init__(self, width: int = 1280, height: int = 800, name: str = "FastCUA Virtual Display") -> None:
        self.width = int(width)
        self.height = int(height)
        self.name = name
        self._display = None
        self.display_id: int | None = None
        self.bounds: Rect | None = None
        self.last_error: str | None = None

    def start(self) -> bool:
        self.last_error = None
        try:
            import Quartz as Q
            if not hasattr(Q, "CGVirtualDisplay"):
                self.last_error = "CGVirtualDisplay API unavailable in Quartz"
                return False
            desc = Q.CGVirtualDisplayDescriptor.alloc().init()
            desc.setName_(self.name)
            desc.setMaxPixelsWide_(self.width)
            desc.setMaxPixelsHigh_(self.height)
            desc.setSizeInMillimeters_((330, 206))
            desc.setProductID_(0x1234)
            desc.setVendorID_(0x1234)
            desc.setSerialNum_(0x0001)
            mode = Q.CGVirtualDisplayMode.alloc().initWithWidth_height_refreshRate_(self.width, self.height, 60.0)
            settings = Q.CGVirtualDisplaySettings.alloc().init()
            settings.setHiDPI_(0)
            settings.setModes_([mode])
            disp = Q.CGVirtualDisplay.alloc().initWithDescriptor_(desc)
            if disp is None or not disp.applySettings_(settings):
                self.last_error = "CGVirtualDisplay init or applySettings failed"
                return False
            self._display = disp
            self.display_id = int(disp.displayID())
            b = Q.CGDisplayBounds(self.display_id)
            self.bounds = Rect(float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height))
            return True
        except Exception as e:
            self._display = None
            self.last_error = str(e)
            return False

    def stop(self) -> None:
        self._display = None
        self.display_id = None
        self.bounds = None


class PidBackend:
    """Context manager combining `resolve_app_pid`, `PidInput`, per-window capture, and optional `VirtualDisplay`."""

    def __init__(
        self,
        app_name: str,
        *,
        click_hold_ms: float = 8.0,
        virtual_display: bool = False,
        launch: bool = True,
        window_id: int | None = None,
    ) -> None:
        if window_id is not None:
            if type(window_id) is not int or not 0 < window_id < 2**32:
                raise ValueError("window_id must be a positive 32-bit window number")
            if virtual_display:
                raise ValueError("cannot move a pinned window to a virtual display")
        self.requested_window_id = window_id
        self.capture_ms = None
        self.capture_error = None
        self.app_name = app_name
        self.click_hold_ms = click_hold_ms
        self.use_virtual_display = virtual_display
        self.launch = launch
        self.pid: int | None = None
        self.window_id: int | None = None
        self._vdisp: VirtualDisplay | None = None
        self._input: PidInput | None = None
        self.virtual_display_moved: bool = False
        self.virtual_display_error: str | None = None
        self._prev_front_pid: int | None = None
        self._closed: bool = False
        self.image_unavailable = False
        self._image_lock = threading.Lock()
        self._image_epoch = 0

    def _require_observation(self) -> None:
        with self._image_lock:
            self._image_epoch += 1
            self.image_unavailable = True

    def acknowledge_observation(self, info: dict) -> None:
        """Only a fresh observation can re-enable input, never the preview pump."""
        with self._image_lock:
            if (info.get("pid") == self.pid and info.get("window_id") == self.window_id
                    and info.get("image_epoch") == self._image_epoch):
                self.image_unavailable = False

    def ax_window(self):
        if self._closed or self.pid is None or self.window_id is None:
            return None
        info = window_info_by_id(self.pid, self.window_id)
        return _bound_ax_window(self.pid, info) if info else None

    @property
    def input(self) -> PidInput:
        if self._input is None:
            raise RuntimeError("PidBackend not started")
        return self._input

    def _verify_bound_window(self) -> WindowInfo:
        if self._closed or self.pid is None:
            raise RuntimeError("PidBackend not started")
        if self.window_id is None:
            raise RuntimeError("PID input requires a bound window")
        bound = window_info_by_id(self.pid, self.window_id)
        if bound is None:
            raise RuntimeError(
                f"Bound window {self.window_id} for {self.app_name!r} (pid={self.pid}) is no longer available"
            )
        if _is_thumbnail(bound):
            self._require_observation()
        if self.image_unavailable:
            raise WindowImageUnavailable("PID window is read-only; restore it and observe again before input")
        # A newly hidden window can retain its full bounds but lose its backing image.
        if not getattr(bound, "on_screen", True):
            self.capture()
        if self.requested_window_id is not None:
            # PID injection cannot choose among the application's windows.
            # Never promote a different one, including a thumbnail or dialog.
            front = next((w for w in windows_for_pid(self.pid) if w.on_screen), None)
        else:
            front = window_info_for_pid(self.pid, prefer_frontmost=True)
        if front is None or front.window_id != self.window_id:
            raise RuntimeError(
                f"Frontmost window of {self.app_name!r} (pid={self.pid}) changed from {self.window_id} "
                f"to {getattr(front, 'window_id', None)}; refusing to send input to a different window"
            )
        return bound

    def matches_app(self, name: str) -> bool:
        """An alias for the same running process must keep the original window binding."""
        try:
            return self.pid is not None and resolve_app_pid(name, launch=False) == self.pid
        except RuntimeError:
            return False

    def start(self) -> "PidBackend":
        self.pid = resolve_app_pid(self.app_name, launch=self.launch and self.requested_window_id is None)
        # Never relaunch, retarget or wait for an unrelated window when pinned.
        deadline = time.monotonic() + 4.0
        while True:
            if self.requested_window_id is not None:
                initial_win = window_info_by_id(self.pid, self.requested_window_id)
                if initial_win is None:
                    raise RuntimeError("Requested window does not belong to the running application")
            else:
                initial_win = window_info_for_pid(self.pid, prefer_frontmost=True)
            if initial_win is not None:
                self.window_id = initial_win.window_id
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"{self.app_name!r} is running (pid={self.pid}) but has no capturable window; "
                    "open a window and check Screen Recording permission"
                )
            time.sleep(0.1)
        self.virtual_display_moved = False
        self.virtual_display_error = None
        if self.use_virtual_display:
            vd = VirtualDisplay()
            if vd.start() and vd.bounds is not None:
                self._vdisp = vd
                self.virtual_display_moved = move_window_to_rect(self.pid, vd.bounds)
                if not self.virtual_display_moved:
                    self.virtual_display_error = "move_window_to_rect returned False"
                    print(
                        f"[pid] warning: failed to move {self.app_name!r} (pid={self.pid}) onto virtual display; "
                        "window remains on its current screen",
                        flush=True,
                    )
                time.sleep(0.15)
            else:
                self.virtual_display_error = vd.last_error or "VirtualDisplay failed to start"
                print(
                    f"[pid] warning: virtual display unavailable ({self.virtual_display_error}); "
                    f"keeping {self.app_name!r} on its current screen",
                    flush=True,
                )
        self._input = PidInput(self.pid, click_hold_ms=self.click_hold_ms, before_post=self._verify_bound_window)
        return self

    def capture(self) -> tuple[Frame, dict]:
        started = time.monotonic()
        try:
            result = self._capture()
        except Exception as exc:
            self.capture_error = type(exc).__name__
            raise
        else:
            self.capture_error = None
            return result
        finally:
            self.capture_ms = round((time.monotonic() - started) * 1000, 2)

    def _capture(self) -> tuple[Frame, dict]:
        with self._image_lock:
            image_epoch = self._image_epoch
        if self._closed or self.pid is None:
            raise RuntimeError("PidBackend not started")
        if self.window_id is None:
            winfo = window_info_for_pid(self.pid, prefer_frontmost=True)
            if winfo is None:
                raise RuntimeError(f"No capturable window found for {self.app_name!r} (pid={self.pid})")
            self.window_id = winfo.window_id
        else:
            winfo = window_info_by_id(self.pid, self.window_id)
            if winfo is None:
                raise RuntimeError(
                    f"Bound window {self.window_id} for {self.app_name!r} (pid={self.pid}) was closed"
                )
        try:
            if _is_thumbnail(winfo):
                raise WindowImageUnavailable(f"Window {winfo.window_id} is a Stage Manager thumbnail")
            frame = _capture_pid_window(winfo)
            if self.requested_window_id is not None:
                after = window_info_by_id(self.pid, self.window_id)
                if after is None or after.bounds != winfo.bounds or after.on_screen != winfo.on_screen:
                    raise WindowImageUnavailable("Pinned window changed during capture")
        except WindowImageUnavailable:
            self._require_observation()
            raise
        return frame, {
            "backend": "pid",
            "app": winfo.owner or self.app_name,
            "pid": self.pid,
            "window_id": winfo.window_id,
            "image_epoch": image_epoch,
            "window_title": winfo.title,
            "window_rect": winfo.bounds,
        }

    def reveal_for_user(self) -> bool:
        if self.pid is None:
            return False
        try:
            from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication, NSWorkspace
            fa = NSWorkspace.sharedWorkspace().frontmostApplication()
            if fa is not None and int(fa.processIdentifier()) != self.pid:
                self._prev_front_pid = int(fa.processIdentifier())
        except Exception:
            pass
        if self.requested_window_id is not None and self.ax_window() is None:
            return False
        if self.virtual_display_moved and self._vdisp is not None and self._vdisp.bounds is not None:
            move_window_to_rect(self.pid, Rect(120.0, 80.0, 1280.0, 800.0))
        try:
            import ApplicationServices as AS
            app_el = AS.AXUIElementCreateApplication(int(self.pid))
            AS.AXUIElementSetAttributeValue(app_el, "AXHidden", False)
        except Exception:
            pass
        try:
            from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication
            ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(self.pid))
            if ra is not None:
                ra.unhide()
                ra.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
            from . import ax
            if ax.is_trusted():
                import ApplicationServices as AS
                app_el = ax.app_element(int(self.pid))
                win = self.ax_window()
                if win is None and self.requested_window_id is None:
                    win = ax._attr(app_el, "AXFocusedWindow")
                if win is None and self.requested_window_id is None:
                    wins_ax = ax._attr(app_el, "AXWindows")
                    win = wins_ax[0] if ax._is_seq(wins_ax) and len(wins_ax) > 0 else None
                if win is not None:
                    AS.AXUIElementPerformAction(win, "AXRaise")
            return True
        except Exception:
            return False

    def hide_for_background(self) -> bool:
        if self.pid is None:
            return False
        if self.virtual_display_moved and self._vdisp is not None and self._vdisp.bounds is not None:
            move_window_to_rect(self.pid, self._vdisp.bounds)
            return True
        if self._prev_front_pid and self._prev_front_pid != self.pid:
            try:
                from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication
                ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(self._prev_front_pid))
                if ra is not None:
                    ra.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
                    return True
            except Exception:
                pass
        return False

    def has_live_window(self) -> bool:
        if self._closed or self.pid is None:
            return False
        if self.window_id is not None:
            return window_info_by_id(self.pid, self.window_id) is not None
        return window_info_for_pid(self.pid) is not None

    def is_alive(self) -> bool:
        if self._closed or self.pid is None:
            return False
        try:
            os.kill(int(self.pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        except Exception:
            return False
        return self.has_live_window()

    def close(self) -> None:
        self._closed = True
        if self._vdisp is not None:
            self._vdisp.stop()
            self._vdisp = None

    def __enter__(self) -> "PidBackend":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()
