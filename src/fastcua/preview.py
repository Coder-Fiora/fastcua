"""Top-right Picture-in-Picture HUD preview window for FastCUA.

Runs as a lightweight child process (`python -m fastcua.preview`) so AppKit's main-thread
event loop never blocks the VLM streaming loop. Uses `NSWindowSharingNone` so macOS
ScreenCaptureKit / CGWindowList screenshots never capture the preview window itself.
"""
from __future__ import annotations

import base64
from collections import deque
import json
import queue
import subprocess
import sys
import threading
import time
from typing import Callable


class _PageStream:
    """A dedicated target socket so screencast events cannot consume action replies."""

    def __init__(self, url):
        from .cdp import _SimpleWS
        self.url = url
        self.ws = _SimpleWS(url, timeout_s=1.0)
        self.poller = None
        self._seq = 0
        self._first_deadline = time.monotonic() + 0.8
        try:
            self._send("Page.startScreencast", format="jpeg", quality=62,
                       maxWidth=680, maxHeight=440, everyNthFrame=1)
        except Exception:
            self.ws.close()
            raise

    def _send(self, method, **params):
        self._seq += 1
        self.ws.send_text(json.dumps({"id": self._seq, "method": method, "params": params}))

    def _fallback(self):
        # Some Chromium targets can't stream while hidden. Poll only this page.
        from .cdp import CDPClient
        self.ws.close()
        self.poller = CDPClient(self.url, timeout_s=1.0)
        return self.read()

    def read(self):
        if self.poller is not None:
            started = time.monotonic()
            return self.poller.call("Page.captureScreenshot", {
                "format": "jpeg", "quality": 55, "fromSurface": True,
            })["data"], started
        latest = None
        deadline = time.monotonic() + 0.10
        while time.monotonic() < deadline and self.ws.readable(0 if latest else 0.05):
            event = json.loads(self.ws.recv_text())
            method, p = event.get("method"), event.get("params") or {}
            if event.get("id") == 1 and "error" in event:
                return self._fallback()
            if method == "Page.screencastVisibilityChanged" and not p.get("visible"):
                return self._fallback()
            if method == "Inspector.detached":
                raise ConnectionError("Preview target detached")
            if method == "Page.screencastFrame":
                self._send("Page.screencastFrameAck", sessionId=p["sessionId"])
                self._first_deadline = None
                now = time.monotonic()
                stamp = (p.get("metadata") or {}).get("timestamp")
                age = max(0, time.time() - stamp) if stamp else 0
                latest = p["data"], now - age
        if self._first_deadline and time.monotonic() > self._first_deadline:
            return self._fallback()
        return latest

    def close(self):
        self.ws.close()
        if self.poller is not None:
            self.poller.close()


_RESTART_DELAYS = (0.2, 0.8)


class PreviewClient:
    """Non-blocking IPC client managing the top-right HUD preview subprocess."""

    def __init__(
        self,
        *,
        on_stop: Callable[[], None] | None = None,
        on_takeover: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        width: int = 340,
        height: int = 220,
        title: str = "FastCUA Live",
        proc_factory=None,
    ) -> None:
        self._on_stop = on_stop
        self._on_takeover = on_takeover
        self._on_resume = on_resume
        self.width = int(width)
        self.height = int(height)
        self.title = title
        self._proc_factory = proc_factory
        self._proc: subprocess.Popen | None = None
        self._write_lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._ready = threading.Event()
        self._exhausted = False
        self._restarts = 0
        self._last_exit = None
        self._frames = deque(maxlen=120)
        self._capture_ms = None
        self._error = None
        self._reader_thread: threading.Thread | None = None
        self._closed = False
        self._commands = queue.SimpleQueue()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._stream: threading.Thread | None = None
        self.owner_pid = 0
        self._frame_cond = threading.Condition()
        self._last_capture = 0.0
        self._cursor = None
        self._click_until = 0.0
        self._active_until = 0.0
        self._paused = False

    @property
    def alive(self) -> bool:
        proc = self._proc
        return (self._ready.is_set() and not self._stop.is_set() and proc is not None
                and getattr(proc, "poll", lambda: None)() is None)

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    def diagnostics(self) -> dict:
        alive = self.alive
        with self._frame_cond:
            cutoff = time.monotonic() - 1
            return {
                "alive": alive,
                "state": ("closed" if self._closed or self._stop.is_set() else
                          "failed" if self._exhausted else "running" if alive else "restarting"),
                "fps": sum(stamp > cutoff for stamp in self._frames) if alive else 0,
                "capture_ms": self._capture_ms,
                "last_error": self._error,
                "restarts": self._restarts,
                "last_exit": self._last_exit,
            }

    def _spawn(self) -> bool:
        cmd = [sys.executable, "-m", "fastcua.preview", "--width", str(self.width),
               "--height", str(self.height), "--title", self.title]
        with self._lifecycle:
            if self._closed or self._stop.is_set():
                return False
            try:
                self._proc = (self._proc_factory(cmd) if self._proc_factory is not None else
                              subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               stderr=subprocess.DEVNULL))
            except Exception as exc:
                self._error = type(exc).__name__
                return False
            self._ready.set()
            return True

    def start(self) -> bool:
        if self._closed:
            return False
        if self._proc is not None:
            return self.alive
        if not self._spawn():
            return False

        self._controls = threading.Thread(target=self._run_controls, daemon=True, name="fc-hud-controls")
        self._controls.start()
        self._reader_thread = threading.Thread(
            target=self._read_events, daemon=True, name="fc-preview-rx",
        )
        self._reader_thread.start()
        return True

    def _read_events(self) -> None:
        # Keep one reader, control worker and stream across child replacements.
        try:
            while not self._stop.is_set():
                proc = self._proc
                if proc is None or proc.stdout is None:
                    return
                try:
                    for raw in proc.stdout:
                        if self._closed:
                            return
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if line == "STOP":
                            self._stop.set()
                            self._wake.set()
                            if self._on_stop is not None:
                                self._on_stop()
                            return
                        if line in ("TAKEOVER", "RESUME"):
                            self._commands.put(line)
                except OSError:
                    pass
                if self._stop.is_set() or not hasattr(proc, "poll"):
                    return
                # A synthetic stream can end independently of its process.
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=0.25)
                    except (subprocess.TimeoutExpired, AttributeError):
                        return
                if proc.poll() is None or self._stop.is_set():
                    return
                if getattr(proc.stdin, "closed", False):
                    self._stop.set()
                    self._wake.set()
                    return
                self._ready.clear()
                self._last_exit = proc.poll()
                self._error = "preview_exited"
                # A broken pipe can fail again on flush during close.
                for pipe in (proc.stdin, proc.stdout):
                    try:
                        if pipe is not None and hasattr(pipe, "close"):
                            pipe.close()
                    except OSError:
                        pass
                while self._restarts < len(_RESTART_DELAYS):
                    if self._stop.wait(_RESTART_DELAYS[self._restarts]):
                        return
                    self._restarts += 1
                    if self._spawn():
                        self.set_paused(self._paused)
                        break
                else:
                    self._exhausted = True
                    self._wake.set()
                    return
        finally:
            self._commands.put(None)

    def _run_controls(self) -> None:
        while (cmd := self._commands.get()) is not None:
            if self._closed or self._stop.is_set():
                break
            callback = self._on_takeover if cmd == "TAKEOVER" else self._on_resume
            try:
                if callback is None or callback() is False:
                    self.set_paused(self._paused)
            except Exception:
                self.set_paused(self._paused)

    @property
    def streaming(self) -> bool:
        return self._stream is not None

    def start_stream(self, obj, *, backend, fps, revision, capture_fn=None) -> None:
        """One read-only producer per HUD. Never reads from the action WebSocket."""
        if self.streaming or self._closed or self._proc is None:
            return
        self._stream = threading.Thread(
            target=self._pump, name="fc-preview-stream", daemon=True,
            args=(obj, backend, 1 / max(1, min(30, fps)), revision, capture_fn),
        )
        self._stream.start()

    def watch_owner(self, pid: int | None, on_exit=None) -> None:
        from .preview_owner import caller_pid, wait_for_exit

        self.owner_pid = caller_pid() if pid is None else pid
        if self.owner_pid <= 1 or self._proc is None:
            return

        def watch():
            if wait_for_exit(self.owner_pid, self._stop) and not self._stop.is_set():
                if on_exit is None:
                    self.close()
                else:
                    on_exit(self)

        threading.Thread(target=watch, name="fc-preview-owner", daemon=True).start()

    def wait_for_frame(self, timeout=0.25) -> bool:
        """Bounded final refresh, including when an action and done share a turn."""
        after = time.monotonic()
        self._wake.set()
        with self._frame_cond:
            return self._frame_cond.wait_for(lambda: self._last_capture >= after, timeout)

    def _pump(self, obj, backend, period, revision, capture_fn):
        connection = None
        previous = last_jpg = last_overlay = last_pixels = None
        seq = 0
        deadline = time.monotonic()
        failed = False

        def target():
            return (revision(), getattr(obj, "_active_target_id", None),
                    getattr(obj, "_active_ws_url", None), getattr(obj, "window_id", None), self._proc)

        def disconnect():
            nonlocal connection
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass
                connection = None

        try:
            while not self._stop.is_set():
                self._wake.clear()
                if self._exhausted:
                    return
                if not self.alive:
                    disconnect()
                    self._stop.wait(0.05)
                    continue
                started = time.monotonic()
                key = target()
                if previous != key:
                    if previous is not None:
                        self._cursor = None
                        self._click_until = 0
                        self._send_payload({"cmd": "clear"})
                    disconnect()
                    previous, last_jpg, last_pixels, failed = key, None, None, False
                try:
                    captured = started
                    capture_end = None
                    if backend == "cdp":
                        if not key[2]:
                            raise RuntimeError("No bound page")
                        if connection is None:
                            connection = _PageStream(key[2])
                        result = connection.read()
                        if result is None:
                            continue  # Static page. Chromium pushes the next change.
                        jpg, captured = result
                    elif backend == "vm":
                        jpg = base64.b64encode(obj.preview_jpeg()).decode("ascii")
                    else:
                        frame, _ = (capture_fn or obj.capture)()
                        capture_end = time.monotonic()
                        if max(frame.width, frame.height) > 640:
                            frame = frame.resized(640)
                        if backend == "pid":
                            import numpy as np
                            # Compare the entire preview, never a sample that can
                            # miss a small edit. Keep no copy of the full window.
                            if last_pixels is not None and np.array_equal(last_pixels, frame.image):
                                jpg = last_jpg
                            else:
                                jpg = base64.b64encode(frame.encode_jpeg(60)).decode("ascii")
                                last_pixels = frame.image.copy()
                        else:
                            jpg = base64.b64encode(frame.encode_jpeg(60)).decode("ascii")
                    if not jpg:
                        raise RuntimeError("Empty frame")
                except Exception as exc:
                    self._error = type(exc).__name__
                    disconnect()
                    if not failed:
                        self._send_payload({"cmd": "clear", "offline": True})
                    failed, last_jpg, last_pixels = True, None, None
                    self._stop.wait(0.5)
                    continue
                if self._stop.is_set() or key != target():
                    continue
                now = time.monotonic()
                if jpg != last_jpg:
                    self._active_until = now + 1.0
                failed = False
                overlay = (self._cursor, now < self._click_until)
                if self._paused or (backend == "cdp" and getattr(obj, "show_cursor", False)):
                    overlay = (None, False)
                if jpg != last_jpg or overlay != last_overlay:
                    seq += 1
                    if not self._send_payload({
                        "cmd": "frame", "jpg": jpg, "cursor": overlay[0], "click": overlay[1],
                        "seq": seq, "captured": captured, "rev": key[0], "target": key[1],
                    }):
                        last_pixels = None
                        self._stop.wait(0.05)
                        continue
                    with self._frame_cond:
                        self._frames.append(time.monotonic())
                    last_jpg, last_overlay = jpg, overlay
                with self._frame_cond:
                    self._capture_ms = round(((capture_end or now) - started) * 1000, 2)
                    self._error = None
                    self._last_capture = captured
                    self._frame_cond.notify_all()
                pushing = connection is not None and connection.poller is None
                # Schedule against the previous deadline to avoid accumulating
                # timer jitter. Skip missed slots instead of replaying a backlog.
                if pushing or now < self._active_until:
                    deadline = max(deadline, started - period * 0.5) + period
                    self._stop.wait(max(0, deadline - time.monotonic()))
                else:
                    idle = 0.5 if backend == "pid" else 0.25
                    self._wake.wait(max(0, started + max(period, idle) - time.monotonic()))
                    deadline = time.monotonic()
        finally:
            disconnect()

    def _send_payload(self, payload: dict) -> bool:
        proc = self._proc
        if self._closed or proc is None or proc.stdin is None:
            return False
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            if self._closed or proc is not self._proc:
                return False
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
                return True
            except Exception:
                return False

    def set_paused(self, paused: bool) -> bool:
        self._paused = bool(paused)
        self._wake.set()
        return self._send_payload({"cmd": "state", "paused": bool(paused)})

    def update(
        self,
        frame_jpeg: bytes | None = None,
        *,
        cursor: tuple[float, float] | None = None,
        click: bool = False,
        status: str = "",
        turn: int = 0,
        latency_ms: float = 0.0,
        backend: str = "",
        paused: bool | None = None,
    ) -> bool:
        proc = self._proc
        if self._closed or proc is None or proc.stdin is None:
            return False
        if self._exhausted or (self._stop.is_set() and self.streaming):
            return False
        if self.streaming:
            # The planner's image predates the action. Only forward overlay state.
            if cursor is not None:
                self._cursor = cursor
            now = time.monotonic()
            if click:
                self._click_until = now + 0.18
            self._active_until = now + 1
            self._wake.set()
            return True
        payload: dict = {
            "cmd": "frame",
            "status": status,
            "turn": int(turn),
            "latency_ms": round(float(latency_ms), 1),
            "backend": backend,
            "click": bool(click),
        }
        if paused is not None:
            payload["paused"] = bool(paused)
        if cursor is not None:
            payload["cursor"] = [round(float(cursor[0]), 4), round(float(cursor[1]), 4)]
        if frame_jpeg is not None:
            payload["jpg"] = base64.b64encode(frame_jpeg).decode("ascii")
        return self._send_payload(payload)

    def close(self) -> None:
        self._closed = True
        self._stop.set()
        self._wake.set()
        self._commands.put(None)
        with self._lifecycle:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        if self._stream is not None:
            self._stream.join(timeout=0.15)
        if not self._write_lock.acquire(timeout=0.1):
            try:
                proc.terminate()
            except Exception:
                pass
        else:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            finally:
                self._write_lock.release()
        try:
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    def __enter__(self) -> "PreviewClient":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ------------------------------------------------------------------ AppKit HUD child process

def _fit_size(iw: float, ih: float, width: int, height: int) -> tuple[int, int]:
    """Use the configured dimensions as bounds, not as a fixed letterbox."""
    if iw <= 0 or ih <= 0:
        return width, height
    scale = min(width / iw, height / ih)
    return max(1, round(iw * scale)), max(1, round(ih * scale))


def _run_hud_events(app, closing: Callable[[], bool]) -> None:
    """Dispatch events without NSApplication.run(), which activates the HUD via finishLaunching."""
    import AppKit
    import Foundation
    import objc

    while not closing():
        with objc.autorelease_pool():
            # The default mode also services the stdin reader's main-thread
            # selectors. A quit selector can arrive without a window event.
            event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                AppKit.NSEventMaskAny, Foundation.NSDate.dateWithTimeIntervalSinceNow_(1 / 30),
                Foundation.NSDefaultRunLoopMode, True,
            )
            if event is not None and not closing():
                app.sendEvent_(event)
            if not closing():
                app.updateWindows()


def _run_hud(width: int = 340, height: int = 220, title: str = "FastCUA Live") -> int:
    import AppKit
    import Quartz  # noqa: F401 - register CGColor bridge types for the HUD layers.
    import Foundation
    import objc

    app = AppKit.NSApplication.sharedApplication()
    # Accessory policy: floating HUD without Dock icon or stealing active app menu bar
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    screen = AppKit.NSScreen.mainScreen()
    vf = screen.visibleFrame() if screen is not None else Foundation.NSMakeRect(0, 0, 1440, 900)
    margin = 14
    x0 = vf.origin.x + vf.size.width - width - margin
    y0 = vf.origin.y + vf.size.height - height - margin

    style = (
        AppKit.NSWindowStyleMaskBorderless
        | AppKit.NSWindowStyleMaskNonactivatingPanel
    )
    panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        Foundation.NSMakeRect(x0, y0, width, height),
        style,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    panel.setTitle_(title)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(True)
    panel.setMovableByWindowBackground_(True)
    panel.setLevel_(AppKit.NSFloatingWindowLevel)
    panel.setHidesOnDeactivate_(False)
    panel.setFloatingPanel_(True)
    panel.setBecomesKeyOnlyIfNeeded_(True)
    # Critical: exclude HUD from ScreenCaptureKit / CGWindowList screenshots!
    panel.setSharingType_(AppKit.NSWindowSharingNone)
    panel.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
    )

    hud_state = {"paused": False, "hovering": False}
    closing = False

    def _quit(*, user: bool = False):
        nonlocal closing
        if closing:
            return
        closing = True
        if user:
            try:
                print("STOP", flush=True)
            except BrokenPipeError:
                pass

    class HoverPanelView(AppKit.NSView):
        on_hover = None
        _ta = None

        def updateTrackingAreas(self):
            objc.super(HoverPanelView, self).updateTrackingAreas()
            if self._ta is not None:
                self.removeTrackingArea_(self._ta)
                self._ta = None
            opts = (
                AppKit.NSTrackingMouseEnteredAndExited
                | AppKit.NSTrackingActiveAlways
                | AppKit.NSTrackingInVisibleRect
            )
            self._ta = AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                self.bounds(), opts, self, None,
            )
            self.addTrackingArea_(self._ta)

        def mouseEntered_(self, event):
            if self.on_hover is not None:
                self.on_hover(True)

        def mouseExited_(self, event):
            if self.on_hover is not None:
                self.on_hover(False)

    content = HoverPanelView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, width, height))
    content.setWantsLayer_(True)
    content.layer().setCornerRadius_(14.0)
    content.layer().setMasksToBounds_(True)
    content.layer().setBackgroundColor_(AppKit.NSColor.colorWithRed_green_blue_alpha_(0.07, 0.08, 0.11, 0.96).CGColor())
    content.layer().setBorderWidth_(1.0)
    content.layer().setBorderColor_(AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.16).CGColor())
    panel.setContentView_(content)

    img_view = AppKit.NSImageView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, width, height))
    img_view.setImageFrameStyle_(AppKit.NSImageFrameNone)
    img_view.setImageScaling_(AppKit.NSImageScaleProportionallyUpOrDown)
    content.addSubview_(img_view)

    offline = AppKit.NSTextField.labelWithString_("预览连接中断")
    offline.setTextColor_(AppKit.NSColor.whiteColor())
    offline.sizeToFit()
    offline.setFrameOrigin_(Foundation.NSMakePoint((width - offline.frame().size.width) / 2, height / 2))
    offline.setHidden_(True)
    content.addSubview_(offline)

    class CursorOverlayView(AppKit.NSView):
        cursor_xy = None
        clicked = False

        def isFlipped(self):
            return True

        def drawRect_(self, rect):
            if not self.cursor_xy:
                return
            rx, ry = self.cursor_xy
            bounds = self.bounds()
            img = img_view.image()
            if img is None:
                return
            size = img.size()
            w, h = bounds.size.width, bounds.size.height
            scale = min(w / max(1, size.width), h / max(1, size.height))
            cx = w / 2 + (rx - 0.5) * size.width * scale
            cy = h / 2 + (ry - 0.5) * size.height * scale
            if self.clicked:
                ripple = AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(cx - 11, cy - 11, 22, 22))
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.0, 0.9, 1.0, 0.35).setFill()
                ripple.fill()
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.0, 0.9, 1.0, 0.95).setStroke()
                ripple.setLineWidth_(1.8)
                ripple.stroke()
            dot = AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(cx - 4.5, cy - 4.5, 9, 9))
            AppKit.NSColor.colorWithRed_green_blue_alpha_(0.0, 0.92, 1.0, 1.0).setFill()
            dot.fill()
            AppKit.NSColor.whiteColor().setStroke()
            dot.setLineWidth_(1.2)
            dot.stroke()

    overlay = CursorOverlayView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, width, height))
    content.addSubview_(overlay)

    class PillButton(AppKit.NSButton):
        def acceptsFirstMouse_(self, event):
            return True

        def mouseDownCanMoveWindow(self):
            return False

    class CloseCircleButton(PillButton):
        _btn_hover = False
        _cta = None

        def updateTrackingAreas(self):
            objc.super(CloseCircleButton, self).updateTrackingAreas()
            if self._cta is not None:
                self.removeTrackingArea_(self._cta)
                self._cta = None
            opts = (
                AppKit.NSTrackingMouseEnteredAndExited
                | AppKit.NSTrackingActiveAlways
                | AppKit.NSTrackingInVisibleRect
            )
            self._cta = AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                self.bounds(), opts, self, None,
            )
            self.addTrackingArea_(self._cta)

        def mouseEntered_(self, event):
            self._btn_hover = True
            self.setNeedsDisplay_(True)

        def mouseExited_(self, event):
            self._btn_hover = False
            self.setNeedsDisplay_(True)

        def drawRect_(self, rect):
            if self.layer() is not None:
                bg = (
                    AppKit.NSColor.colorWithRed_green_blue_alpha_(239 / 255.0, 68 / 255.0, 68 / 255.0, 0.94).CGColor()
                    if self._btn_hover
                    else AppKit.NSColor.colorWithRed_green_blue_alpha_(18 / 255.0, 22 / 255.0, 30 / 255.0, 0.86).CGColor()
                )
                self.layer().setBackgroundColor_(bg)
            b = self.bounds()
            cx = b.size.width / 2.0
            cy = b.size.height / 2.0
            d = 4.0
            path = AppKit.NSBezierPath.bezierPath()
            path.moveToPoint_(Foundation.NSMakePoint(cx - d, cy - d))
            path.lineToPoint_(Foundation.NSMakePoint(cx + d, cy + d))
            path.moveToPoint_(Foundation.NSMakePoint(cx - d, cy + d))
            path.lineToPoint_(Foundation.NSMakePoint(cx + d, cy - d))
            path.setLineWidth_(1.6)
            path.setLineCapStyle_(AppKit.NSLineCapStyleRound)
            AppKit.NSColor.whiteColor().setStroke()
            path.stroke()

    pill_w, pill_h = 124, 32
    pill_x = max(8.0, (width - pill_w) / 2.0)
    action_btn = PillButton.alloc().initWithFrame_(Foundation.NSMakeRect(pill_x, 12, pill_w, pill_h))
    action_btn.setBordered_(False)
    action_btn.setButtonType_(AppKit.NSButtonTypeMomentaryChange)
    action_btn.setWantsLayer_(True)
    action_btn.layer().setCornerRadius_(pill_h / 2.0)
    action_btn.layer().setMasksToBounds_(True)
    action_btn.setHidden_(True)
    action_btn.setAlphaValue_(0.0)
    content.addSubview_(action_btn)

    close_sz = 24.0
    close_btn = CloseCircleButton.alloc().initWithFrame_(
        Foundation.NSMakeRect(max(8.0, width - close_sz - 8.0), max(8.0, height - close_sz - 8.0), close_sz, close_sz)
    )
    close_btn.setBordered_(False)
    close_btn.setTitle_("")
    close_btn.setButtonType_(AppKit.NSButtonTypeMomentaryChange)
    close_btn.setWantsLayer_(True)
    close_btn.layer().setCornerRadius_(close_sz / 2.0)
    close_btn.layer().setMasksToBounds_(True)
    close_btn.layer().setBorderWidth_(1.0)
    close_btn.layer().setBorderColor_(AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.28).CGColor())
    close_btn.setHidden_(True)
    close_btn.setAlphaValue_(0.0)
    content.addSubview_(close_btn)

    def _fit_window(image):
        size = image.size()
        w, h = _fit_size(size.width, size.height, width, height)
        old = panel.frame()
        if old.size.width == w and old.size.height == h:
            return
        # Anchor the current top-right corner, including after the user dragged it.
        x = old.origin.x + old.size.width - w
        y = old.origin.y + old.size.height - h
        panel.setFrame_display_(Foundation.NSMakeRect(x, y, w, h), False)
        rect = Foundation.NSMakeRect(0, 0, w, h)
        img_view.setFrame_(rect)
        overlay.setFrame_(rect)
        button_w = min(pill_w, max(1, w - 12))
        action_btn.setFrame_(Foundation.NSMakeRect((w - button_w) / 2, 12, button_w, pill_h))
        close_btn.setFrameOrigin_(Foundation.NSMakePoint(max(0, w - close_sz - 8), max(0, h - close_sz - 8)))
        label_size = offline.frame().size
        offline.setFrameOrigin_(Foundation.NSMakePoint((w - label_size.width) / 2, (h - label_size.height) / 2))

    def _pill_title(text: str):
        pstyle = AppKit.NSMutableParagraphStyle.alloc().init()
        pstyle.setAlignment_(AppKit.NSTextAlignmentCenter)
        attrs = {
            AppKit.NSForegroundColorAttributeName: AppKit.NSColor.whiteColor(),
            AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(12.5, AppKit.NSFontWeightSemibold),
            AppKit.NSParagraphStyleAttributeName: pstyle,
        }
        return Foundation.NSAttributedString.alloc().initWithString_attributes_(text, attrs)

    def _sync_ui():
        paused = bool(hud_state["paused"])
        hovering = bool(hud_state["hovering"])
        if paused:
            content.layer().setBorderColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(16 / 255.0, 185 / 255.0, 129 / 255.0, 0.78).CGColor()
            )
            content.layer().setBorderWidth_(1.5)
            action_btn.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(16 / 255.0, 185 / 255.0, 129 / 255.0, 0.95).CGColor()
            )
            action_btn.layer().setBorderColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(167 / 255.0, 243 / 255.0, 208 / 255.0, 0.45).CGColor()
            )
            action_btn.layer().setBorderWidth_(1.0)
            action_btn.setAttributedTitle_(_pill_title("恢复中…" if hud_state.get("resuming") else "继续自动"))
            action_btn.setHidden_(False)
            action_btn.setAlphaValue_(1.0 if hovering else 0.94)
        else:
            content.layer().setBorderColor_(AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.16).CGColor())
            content.layer().setBorderWidth_(1.0)
            action_btn.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(18 / 255.0, 22 / 255.0, 30 / 255.0, 0.88).CGColor()
            )
            action_btn.layer().setBorderColor_(AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.28).CGColor())
            action_btn.layer().setBorderWidth_(1.0)
            action_btn.setAttributedTitle_(_pill_title("接管操作"))
            if hovering:
                action_btn.setHidden_(False)
                action_btn.setAlphaValue_(1.0)
            else:
                action_btn.setAlphaValue_(0.0)
                action_btn.setHidden_(True)
        if hovering:
            close_btn.setHidden_(False)
            close_btn.setAlphaValue_(1.0)
            close_btn.setNeedsDisplay_(True)
        else:
            close_btn.setAlphaValue_(0.0)
            close_btn.setHidden_(True)

    def _on_hover(entered: bool):
        hud_state["hovering"] = bool(entered)
        _sync_ui()

    content.on_hover = _on_hover
    _sync_ui()

    # Keep at most one outstanding paint on AppKit's main thread.
    mailbox = [None]
    mailbox_lock = threading.Lock()

    class _Delegate(Foundation.NSObject):
        def onAction_(self, sender):
            if closing or hud_state.get("resuming"):
                return
            resuming = hud_state["paused"]
            hud_state.update(paused=True, resuming=resuming)
            sys.stdout.write("RESUME\n" if resuming else "TAKEOVER\n")
            sys.stdout.flush()
            _sync_ui()

        def onClose_(self, sender):
            _quit(user=True)

        def windowWillClose_(self, notif):
            _quit(user=True)

        def applyPayload_(self, payload):
            if closing:
                return
            try:
                cmd = payload.get("cmd")
                if cmd == "quit":
                    _quit()
                    return
                if cmd == "state":
                    hud_state["resuming"] = False
                    hud_state["paused"] = bool(payload.get("paused", False))
                    _sync_ui()
                    return
                if cmd == "paint":
                    with mailbox_lock:
                        payload, mailbox[0] = mailbox[0], None
                if payload.get("cmd") == "clear":
                    img_view.setImage_(None)
                    overlay.cursor_xy = None
                    overlay.setNeedsDisplay_(True)
                    offline.setHidden_(not payload.get("offline", False))
                    return
                raw = payload.get("jpeg")
                if raw:
                    ns_data = Foundation.NSData.dataWithBytes_length_(raw, len(raw))
                    ns_img = AppKit.NSImage.alloc().initWithData_(ns_data)
                    if ns_img is not None:
                        _fit_window(ns_img)
                        offline.setHidden_(True)
                        img_view.setImage_(ns_img)
                        img_view.setNeedsDisplay_(True)
                        content.setNeedsDisplay_(True)
                cur = payload.get("cursor")
                overlay.cursor_xy = (float(cur[0]), float(cur[1])) if (isinstance(cur, list) and len(cur) >= 2) else None
                overlay.clicked = bool(payload.get("click", False))
                overlay.setNeedsDisplay_(True)
            except Exception:
                pass

    delegate = _Delegate.alloc().init()
    panel.setDelegate_(delegate)

    action_btn.setTarget_(delegate)
    action_btn.setAction_(objc.selector(delegate.onAction_, signature=b"v@:@"))

    close_btn.setTarget_(delegate)
    close_btn.setAction_(objc.selector(delegate.onClose_, signature=b"v@:@"))

    def _read_commands(stream):
        for line in stream:
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("cmd") == "quit":
                return
            if payload.get("cmd") in ("clear", "frame"):
                try:
                    payload["jpeg"] = base64.b64decode(payload.pop("jpg", ""))
                except (TypeError, ValueError):
                    continue
                with mailbox_lock:
                    pending = mailbox[0] is not None
                    mailbox[0] = payload
                if pending:
                    continue
                payload = {"cmd": "paint"}
            with objc.autorelease_pool():
                delegate.performSelectorOnMainThread_withObject_waitUntilDone_("applyPayload:", payload, False)

    def _stdin_reader():
        try:
            # A user close may leave this daemon thread waiting on the pipe.
            # Keep its buffer separate from sys.stdin's shutdown lock.
            with open(sys.stdin.fileno(), "rb", closefd=False) as stream:
                _read_commands(stream)
        finally:
            with objc.autorelease_pool():
                delegate.performSelectorOnMainThread_withObject_waitUntilDone_("applyPayload:", {"cmd": "quit"}, False)

    t = threading.Thread(target=_stdin_reader, daemon=True, name="fc-hud-stdin")
    t.start()

    panel.orderFrontRegardless()
    _run_hud_events(app, lambda: closing)
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser("fastcua.preview")
    ap.add_argument("--width", type=int, default=340)
    ap.add_argument("--height", type=int, default=220)
    ap.add_argument("--title", default="FastCUA Live")
    args = ap.parse_args(argv)
    return _run_hud(width=args.width, height=args.height, title=args.title)


if __name__ == "__main__":
    sys.exit(main())
