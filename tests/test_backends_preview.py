"""Unit & regression tests for non-intrusive backends (CDP, PidInput, VM), PiP Preview HUD, and review fixes."""
from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from fastcua.cdp_live import CDPInput, CDPLiveSession, _PersistentCDP, _decode_image_bytes
from fastcua.config import Config
from fastcua.geometry import Frame, Rect
from fastcua.preview import PreviewClient
from fastcua.realtime import RealtimeEngine, auto_select_backend
from fastcua.safety import Safety
from fastcua.vm_backend import VMBridgeServer, VMClientBackend, _decode_jpeg


def _make_sample_jpeg(w: int = 320, h: int = 200, rgb: tuple[int, int, int] = (0, 180, 0)) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = rgb[0]
    img[:, :, 1] = rgb[1]
    img[:, :, 2] = rgb[2]
    return Frame(img, 0.0, 0.0, 1.0).encode_jpeg(95)


class _FakeCDP:
    def __init__(self, rgb: tuple[int, int, int] = (0, 180, 0)) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.closed = False
        self._jpg_b64 = base64.b64encode(_make_sample_jpeg(640, 400, rgb=rgb)).decode("ascii")

    def call(self, method: str, params: dict | None = None) -> dict:
        self.calls.append((method, params or {}))
        if method == "Page.captureScreenshot":
            return {"data": self._jpg_b64}
        if method == "Page.getLayoutMetrics":
            return {"cssVisualViewport": {"clientWidth": 320, "clientHeight": 200}}
        return {}

    def close(self) -> None:
        self.closed = True


class _FakeInput:
    def __init__(self) -> None:
        self.hold = 0.008
        self.events: list[tuple] = []

    def move(self, x: float, y: float) -> None:
        self.events.append(("move", round(x, 1), round(y, 1)))

    def click(self, x: float, y: float, button: str = "left", count: int = 1) -> None:
        self.events.append(("click", round(x, 1), round(y, 1), button, count))

    def drag(self, x1: float, y1: float, x2: float, y2: float, duration_ms: float = 180.0, steps: int = 12) -> None:
        self.events.append(("drag", round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)))

    def scroll(self, x: float, y: float, dy: int = -5, dx: int = 0) -> None:
        self.events.append(("scroll", round(x, 1), round(y, 1), dy, dx))

    def hotkey(self, *keys: str) -> None:
        self.events.append(("hotkey", keys))

    def type_unicode(self, text: str, chunk: int = 4) -> None:
        self.events.append(("type_unicode", text))

    def type_text(self, text: str, paste_threshold: int = 24) -> str:
        self.events.append(("type_text", text))
        return "fake"


class TestCDPBackend(unittest.TestCase):
    def test_cdp_session_capture_dpr_and_cursor_overlay(self) -> None:
        fake = _FakeCDP()
        with CDPLiveSession(cdp_client=fake, show_cursor=True, click_hold_ms=0) as sess:
            methods = [m for m, _ in fake.calls]
            self.assertIn("Page.enable", methods)
            self.assertIn("Page.addScriptToEvaluateOnNewDocument", methods)

            frame, info = sess.capture()
            self.assertEqual(info["backend"], "cdp")
            self.assertEqual(frame.width, 640)
            self.assertEqual(frame.height, 400)
            self.assertAlmostEqual(frame.px_per_pt, 2.0, places=2)
            sx, sy = frame.rel1000_to_screen(500, 500)
            self.assertAlmostEqual(sx, 160.0, places=1)
            self.assertAlmostEqual(sy, 100.0, places=1)

            sess.input.click(sx, sy, button="left", count=2)
            sess.input.scroll(sx, sy, dy=-3, dx=0)
            sess.input.hotkey("cmd", "l")
            sess.input.type_text("hello\nworld")

        self.assertTrue(fake.closed)
        mouse_calls = [p for m, p in fake.calls if m == "Input.dispatchMouseEvent"]
        types_sent = [p["type"] for p in mouse_calls]
        self.assertIn("mousePressed", types_sent)
        self.assertIn("mouseReleased", types_sent)
        self.assertIn("mouseWheel", types_sent)

        insert_calls = [p["text"] for m, p in fake.calls if m == "Input.insertText"]
        self.assertEqual(insert_calls, ["hello", "world"])
        key_calls = [p for m, p in fake.calls if m == "Input.dispatchKeyEvent"]
        self.assertTrue(any(p.get("key") == "l" and p.get("modifiers") == 4 for p in key_calls))
        self.assertTrue(any(p.get("key") == "Enter" for p in key_calls))

    def test_cdp_discover_tabs_tuple_and_persistent_client_framing(self) -> None:
        """Regression P1 #3 + Round 3 P2 #2: isolated /json/new HTTP mocking; verifies dedicated tab attach & close."""
        sent_frames: list[str] = []
        http_reqs: list[str] = []

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._p = payload

            def read(self) -> bytes:
                return self._p

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

        class _FakeSimpleWS:
            def __init__(self, ws_url: str, timeout_s: float = 8.0) -> None:
                self.ws_url = ws_url
                self.closed = False

            def send_text(self, text: str) -> None:
                sent_frames.append(text)

            def recv_text(self) -> str:
                req = json.loads(sent_frames[-1])
                return json.dumps({"id": req["id"], "result": {"ok": True}})

            def close(self) -> None:
                self.closed = True

        old_ws_url = "ws://" + "127.0.0.1:9222/devtools/page/OLD_ABC"
        new_ws_url = "ws://" + "127.0.0.1:9222/devtools/page/NEW_DEDICATED"

        def _fake_urlopen(req, timeout=2.0):
            u = req.full_url if hasattr(req, "full_url") else str(req)
            http_reqs.append(u)
            if "/json/new" in u:
                return _FakeResp(json.dumps({"id": "NEW_DEDICATED", "webSocketDebuggerUrl": new_ws_url}).encode("utf-8"))
            if "/json/close/NEW_DEDICATED" in u:
                return _FakeResp(b"Target is closing")
            raise AssertionError(f"unexpected HTTP url: {u}")

        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9222, [{"id": "OLD_ABC", "webSocketDebuggerUrl": old_ws_url}])), \
             mock.patch("fastcua.cdp_live.urllib.request.urlopen", side_effect=_fake_urlopen), \
             mock.patch("fastcua.cdp._SimpleWS", _FakeSimpleWS):
            with CDPLiveSession(port=9222, show_cursor=False) as sess:
                self.assertEqual(sess._cdp.ws_url, new_ws_url)
                res = sess._cdp.call("Runtime.evaluate", {"expression": "1+1"})
                self.assertEqual(res, {"ok": True})
        self.assertTrue(any("/json/new" in u for u in http_reqs))
        self.assertTrue(any("/json/close/NEW_DEDICATED" in u for u in http_reqs))
        self.assertTrue(any("Page.enable" in s for s in sent_frames))
        self.assertTrue(any("Runtime.evaluate" in s for s in sent_frames))

    def test_cdp_rgb_channel_fidelity(self) -> None:
        """Regression P1 #6: CDP decoded frames must be RGB (no R/B channel swap)."""
        red_cdp = _FakeCDP(rgb=(250, 10, 10))
        with CDPLiveSession(cdp_client=red_cdp, show_cursor=False) as sess:
            fr, _ = sess.capture()
            mean_rgb = fr.image.mean(axis=(0, 1))
            self.assertGreater(mean_rgb[0], 220)
            self.assertLess(mean_rgb[2], 35)

        blue_cdp = _FakeCDP(rgb=(10, 10, 250))
        with CDPLiveSession(cdp_client=blue_cdp, show_cursor=False) as sess:
            fr, _ = sess.capture()
            mean_rgb = fr.image.mean(axis=(0, 1))
            self.assertLess(mean_rgb[0], 35)
            self.assertGreater(mean_rgb[2], 220)


class TestPidInputAndMacOS(unittest.TestCase):
    def test_pid_input_posts_exclusively_to_target_pid(self) -> None:
        posted_pids: list[tuple[int, dict]] = []
        global_posts: list = []

        fake_q = types.ModuleType("Quartz")
        fake_q.kCGEventSourceStateHIDSystemState = 1
        fake_q.kCGEventSourceUserData = 42
        fake_q.kCGMouseEventClickState = 1
        fake_q.kCGEventMouseMoved = 5
        fake_q.kCGEventLeftMouseDown = 1
        fake_q.kCGEventLeftMouseUp = 2
        fake_q.kCGEventRightMouseDown = 3
        fake_q.kCGEventRightMouseUp = 4
        fake_q.kCGEventLeftMouseDragged = 6
        fake_q.kCGMouseButtonLeft = 0
        fake_q.kCGMouseButtonRight = 1
        fake_q.kCGScrollEventUnitLine = 1
        fake_q.kCGEventFlagMaskCommand = 0x100000
        fake_q.kCGEventFlagMaskShift = 0x20000
        fake_q.kCGEventFlagMaskAlternate = 0x80000
        fake_q.kCGEventFlagMaskControl = 0x40000
        fake_q.kCGEventFlagMaskSecondaryFn = 0x800000
        fake_q.CGEventSourceCreate = lambda s: {"src": s}
        fake_q.CGEventCreateMouseEvent = lambda src, t, pt, btn: {"kind": "mouse", "type": t, "pt": pt, "btn": btn}
        fake_q.CGEventCreateScrollWheelEvent = lambda src, u, n, dy, dx: {"kind": "scroll", "dy": dy, "dx": dx}
        fake_q.CGEventCreateKeyboardEvent = lambda src, code, down: {"kind": "key", "code": code, "down": down}
        fake_q.CGEventSetIntegerValueField = lambda ev, k, v: ev.__setitem__(f"f_{k}", v)
        fake_q.CGEventSetLocation = lambda ev, pt: ev.__setitem__("pt", pt)
        fake_q.CGEventSetFlags = lambda ev, fl: ev.__setitem__("flags", fl)
        fake_q.CGEventKeyboardSetUnicodeString = lambda ev, n, s: ev.__setitem__("unicode", s)
        fake_q.CGEventPostToPid = lambda pid, ev: posted_pids.append((pid, dict(ev)))
        fake_q.CGEventPost = lambda tap, ev: global_posts.append((tap, ev))

        with mock.patch.dict(sys.modules, {"Quartz": fake_q}):
            from fastcua.bg_macos import PidInput
            pinp = PidInput(pid=4321, click_hold_ms=0)
            pinp.click(120, 240)
            pinp.scroll(120, 240, dy=-4)
            pinp.hotkey("cmd", "s")
            pinp.type_text("hi\nok")

        self.assertEqual(global_posts, [])
        self.assertTrue(len(posted_pids) >= 8)
        self.assertTrue(all(pid == 4321 for pid, _ in posted_pids))
        self.assertTrue(any(ev.get("unicode") == "hi" for _, ev in posted_pids))
        self.assertTrue(any(ev.get("unicode") == "ok" for _, ev in posted_pids))

    def test_capture_window_by_id_bgra_to_rgb(self) -> None:
        """Regression P1 #6: CGWindowListCreateImage BGRA pixels must be converted to RGB."""
        h, w = 8, 10
        # Pure RED in BGRA is [B=0, G=0, R=255, A=255]
        bgra = np.zeros((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = 5    # B
        bgra[:, :, 1] = 15   # G
        bgra[:, :, 2] = 245  # R
        bgra[:, :, 3] = 255  # A
        raw_bytes = bgra.tobytes()

        fake_q = types.ModuleType("Quartz")
        fake_q.CGRectNull = object()
        fake_q.kCGWindowListOptionIncludingWindow = 1
        fake_q.kCGWindowImageBoundsIgnoreFraming = 2
        fake_q.CGWindowListCreateImage = lambda *a: "FAKE_IMG"
        fake_q.CGImageGetWidth = lambda img: w
        fake_q.CGImageGetHeight = lambda img: h
        fake_q.CGImageGetBytesPerRow = lambda img: w * 4
        fake_q.CGImageGetDataProvider = lambda img: "FAKE_PROV"
        fake_q.CGDataProviderCopyData = lambda prov: raw_bytes

        with mock.patch.dict(sys.modules, {"Quartz": fake_q}):
            from fastcua.bg_macos import capture_window_by_id
            fr = capture_window_by_id(99, Rect(10, 20, 10, 8))
            self.assertEqual(tuple(fr.image[0, 0]), (245, 15, 5))

    def test_move_window_to_rect_uses_application_services_and_nsarray_sequence(self) -> None:
        """Regression P2 #9 + Round 2 P1 #4: import-order-safe ax patching & non-list PyObjC __NSArrayM sequence support."""
        import fastcua.ax as ax_mod
        from fastcua.bg_macos import VirtualDisplay, move_window_to_rect

        from collections.abc import Sequence

        class _FakeNSArray(Sequence):
            """Simulates PyObjC __NSArrayM (a collections.abc.Sequence, not a Python list/tuple)."""

            def __init__(self, items):
                self._items = list(items)

            def __len__(self):
                return len(self._items)

            def __getitem__(self, idx):
                return self._items[idx]

        calls: list[tuple] = []
        fake_as = types.ModuleType("ApplicationServices")
        fake_as.kAXValueCGPointType = 1
        fake_as.kAXValueCGSizeType = 2
        fake_as.AXValueCreate = lambda typ, val: ("AXVal", typ, val)

        def _set_attr(win, attr, val):
            calls.append((attr, val))
            return 0

        fake_as.AXUIElementSetAttributeValue = _set_attr

        with mock.patch.dict(sys.modules, {"ApplicationServices": fake_as}), \
             mock.patch.object(ax_mod, "is_trusted", return_value=True), \
             mock.patch.object(ax_mod, "app_element", side_effect=lambda pid: ("app", pid)), \
             mock.patch.object(ax_mod, "_attr", side_effect=lambda el, name: _FakeNSArray(["WIN0"]) if name == "AXWindows" else None):
            ok = move_window_to_rect(123, Rect(100, 200, 800, 600))
            self.assertTrue(ok)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], ("AXPosition", ("AXVal", 1, (100.0, 200.0))))
            self.assertEqual(calls[1], ("AXSize", ("AXVal", 2, (800.0, 600.0))))

            # Non-zero AXError must return False
            fake_as.AXUIElementSetAttributeValue = lambda win, attr, val: -25200
            self.assertFalse(move_window_to_rect(123, Rect(100, 200, 800, 600)))

        # VirtualDisplay records last_error when CGVirtualDisplay is unavailable
        fake_q_no_vd = types.ModuleType("Quartz")
        with mock.patch.dict(sys.modules, {"Quartz": fake_q_no_vd}):
            vd = VirtualDisplay()
            self.assertFalse(vd.start())
            self.assertIsNotNone(vd.last_error)


class TestVMBackendRoundTripAndAuth(unittest.TestCase):
    def _make_mock_client(self, srv: VMBridgeServer, *, token: str | None = None, max_side: int = 240) -> VMClientBackend:
        import httpx

        def _dispatch(req: httpx.Request) -> httpx.Response:
            path = req.url.raw_path.decode("ascii")
            hdrs_in = dict(req.headers.items())
            if req.method == "GET":
                code, hdrs, body = srv.handle_get(path, headers=hdrs_in)
            else:
                code, hdrs, body = srv.handle_post(path, req.content, headers=hdrs_in)
            return httpx.Response(code, headers=hdrs, content=body)

        cli = VMClientBackend(port=8765, token=token, max_side=max_side)
        base_url = cli.base_url
        default_hdrs = dict(cli._client.headers.items())
        cli._client.close()
        cli._client = httpx.Client(base_url=base_url, headers=default_hdrs, transport=httpx.MockTransport(_dispatch))
        return cli

    def test_default_bind_loopback_and_non_loopback_requires_token(self) -> None:
        """Regression P0 #2: default host is 127.0.0.1 and non-loopback host requires a non-empty token."""
        srv = VMBridgeServer()
        self.assertEqual(srv.host, "127.0.0.1")

        with self.assertRaises(ValueError):
            VMBridgeServer(host="0.0.0.0")
        with self.assertRaises(ValueError):
            VMBridgeServer(host="0.0.0.0", token="   ")

        srv_net = VMBridgeServer(host="0.0.0.0", token="secret-123")
        self.assertEqual(srv_net.host, "0.0.0.0")
        self.assertEqual(srv_net.token, "secret-123")

    def test_vm_auth_blocks_missing_and_wrong_token_before_capture_or_input(self) -> None:
        """Regression P0 #2: unauthorized requests get 401 without calling capture_fn or inp."""
        cap_calls = {"n": 0}
        fake_inp = _FakeInput()

        def _cap() -> Frame:
            cap_calls["n"] += 1
            return Frame(np.full((80, 120, 3), 90, dtype=np.uint8), 0.0, 0.0, 1.0)

        srv = VMBridgeServer(host="0.0.0.0", token="top-secret", capture_fn=_cap, inp=fake_inp)

        # Missing token
        code, _, _ = srv.handle_get("/frame?quality=75")
        self.assertEqual(code, 401)
        code, _, _ = srv.handle_post("/act", b'{"op":"click","x":10,"y":20}')
        self.assertEqual(code, 401)

        # Wrong token
        bad_hdr = {"Authorization": "Bearer wrong-token"}
        code, _, _ = srv.handle_get("/frame?quality=75", headers=bad_hdr)
        self.assertEqual(code, 401)
        code, _, _ = srv.handle_post("/act", b'{"op":"click","x":10,"y":20}', headers=bad_hdr)
        self.assertEqual(code, 401)

        self.assertEqual(cap_calls["n"], 0)
        self.assertEqual(fake_inp.events, [])

        # Valid token succeeds
        with self._make_mock_client(srv, token="top-secret") as cli:
            fr, _ = cli.capture()
            self.assertEqual(fr.width, 120)
            cli.click(10, 20)
        self.assertEqual(cap_calls["n"], 1)
        self.assertEqual(fake_inp.events, [("click", 10.0, 20.0, "left", 1)])

    def test_http_bridge_and_client_plus_rgb_fidelity(self) -> None:
        """Regression P1 #6: VM round-trip preserves geometry, actions, and RGB channel order."""
        fake_inp = _FakeInput()
        src_img = np.zeros((160, 240, 3), dtype=np.uint8)
        src_img[:, :, 0] = 245  # Pure red in RGB
        src_img[:, :, 1] = 10
        src_img[:, :, 2] = 10
        src_frame = Frame(src_img, 10.0, 20.0, 2.0, time.monotonic(), 2.0)

        srv = VMBridgeServer(host="127.0.0.1", port=0, token="tok1", capture_fn=lambda: src_frame, inp=fake_inp)
        port = None
        try:
            port = srv.start_background()
        except PermissionError:
            port = None

        try:
            cli = VMClientBackend(port=port, token="tok1", max_side=240) if port is not None else self._make_mock_client(srv, token="tok1", max_side=240)
            with cli:
                h = cli.health()
                self.assertTrue(h["ok"])
                self.assertTrue(h["auth_required"])

                fr, info = cli.capture()
                self.assertEqual(info["backend"], "vm")
                self.assertEqual(fr.width, 240)
                self.assertEqual(fr.height, 160)
                self.assertAlmostEqual(fr.origin_x, 10.0)
                self.assertAlmostEqual(fr.origin_y, 20.0)
                self.assertAlmostEqual(fr.px_per_pt, 2.0)
                # Verify RGB not swapped to BGR
                mean_rgb = fr.image.mean(axis=(0, 1))
                self.assertGreater(mean_rgb[0], 215)
                self.assertLess(mean_rgb[2], 35)

                cli.move(50, 60)
                cli.click(70, 80, "right", 2)
                cli.drag(10, 20, 30, 40)
                cli.scroll(70, 80, dy=-3, dx=1)
                cli.hotkey("cmd", "c")
                cli.type_unicode("abc")
                cli.type_text("hello vm")
        finally:
            srv.stop()

        self.assertEqual(
            fake_inp.events,
            [
                ("move", 50.0, 60.0),
                ("click", 70.0, 80.0, "right", 2),
                ("drag", 10.0, 20.0, 30.0, 40.0),
                ("scroll", 70.0, 80.0, -3, 1),
                ("hotkey", ("cmd", "c")),
                ("type_unicode", "abc"),
                ("type_text", "hello vm"),
            ],
        )


class TestPreviewSafetyAndEngineFixes(unittest.TestCase):
    def test_preview_client_ipc_and_stop_signal(self) -> None:
        stdin_buf = io.BytesIO()
        stdout_buf = io.BytesIO(b"STOP\n")
        stopped = threading.Event()

        class _FakeProc:
            def __init__(self) -> None:
                self.stdin = stdin_buf
                self.stdout = stdout_buf
                self.terminated = False

            def wait(self, timeout=None) -> int:
                return 0

            def terminate(self) -> None:
                self.terminated = True

        fake_proc = _FakeProc()
        cli = PreviewClient(on_stop=stopped.set, proc_factory=lambda cmd: fake_proc)
        self.assertTrue(cli.start())
        self.assertTrue(stopped.wait(timeout=1.0))

        ok = cli.update(b"\xff\xd8\xff", cursor=(0.25, 0.75), click=True, status="click", turn=3, latency_ms=142.5, backend="cdp")
        self.assertTrue(ok)
        raw_written = stdin_buf.getvalue().decode("utf-8").strip()
        cli.close()

        msg = json.loads(raw_written.splitlines()[0])
        self.assertEqual(msg["cmd"], "frame")
        self.assertEqual(msg["cursor"], [0.25, 0.75])
        self.assertTrue(msg["click"])
        self.assertEqual(msg["backend"], "cdp")
        self.assertEqual(base64.b64decode(msg["jpg"]), b"\xff\xd8\xff")

    def test_normal_preview_close_does_not_poison_reused_agent(self) -> None:
        """Regression P1 #4: normal PreviewClient.close() ignores late STOP and Safety.reset() clears prior kill."""
        stopped = threading.Event()

        class _DelayedStopStdout:
            def __init__(self) -> None:
                self._gate = threading.Event()
                self._done = False

            def release(self) -> None:
                self._gate.set()

            def __iter__(self):
                return self

            def __next__(self) -> bytes:
                self._gate.wait(timeout=1.0)
                if self._done:
                    raise StopIteration
                self._done = True
                return b"STOP\n"

        out = _DelayedStopStdout()

        class _FakeProc:
            def __init__(self) -> None:
                self.stdin = io.BytesIO()
                self.stdout = out

            def wait(self, timeout=None) -> int:
                out.release()
                time.sleep(0.02)
                return 0

            def terminate(self) -> None:
                pass

        safety = Safety(failsafe_corner=False, pause_on_user_input=False, confirm_dangerous=False)
        cli = PreviewClient(on_stop=lambda: (stopped.set(), safety.kill()), proc_factory=lambda cmd: _FakeProc())
        self.assertTrue(cli.start())
        cli.close()
        time.sleep(0.05)
        self.assertFalse(stopped.is_set())
        self.assertFalse(safety._killed.is_set())

        # Even if a previous run was killed mid-run, safety.reset() restores clean state for next run
        safety.kill()
        self.assertTrue(safety._killed.is_set())
        safety.reset()
        self.assertFalse(safety._killed.is_set())
        safety.check()

    def test_done_and_fail_stop_trailing_actions_immediately(self) -> None:
        """Regression P1 #5: actions emitted after done/fail in same chunk, next chunk, or flush must not run."""
        cfg = Config(home=Path("/tmp/fastcua_test_done_stop"), save_screenshots=False)
        fr = Frame(np.full((200, 320, 3), 50, dtype=np.uint8), 0.0, 0.0, 1.0)

        # Case 1: done + trailing click in same chunk + next chunk
        fake_inp1 = _FakeInput()
        stream1_closed = {"v": False}

        def stream_done(_msgs):
            try:
                yield "«done!»«click!500,500»"
                yield "«click!200,200»"
            finally:
                stream1_closed["v"] = True

        eng1 = RealtimeEngine(
            cfg,
            inp=fake_inp1,
            safety=Safety(False, False, False),
            stream_fn=stream_done,
            capture_fn=lambda: (fr, {"backend": "cdp"}),
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        res1 = eng1.run("stop on done", max_turns=3)
        self.assertTrue(res1.ok)
        self.assertEqual(fake_inp1.events, [])
        self.assertTrue(stream1_closed["v"])

        # Case 2: fail + trailing click + unterminated click
        fake_inp2 = _FakeInput()

        def stream_fail(_msgs):
            yield '«fail!"stop"»«click!500,500»'
            yield "«click!100,100"

        eng2 = RealtimeEngine(
            cfg,
            inp=fake_inp2,
            safety=Safety(False, False, False),
            stream_fn=stream_fail,
            capture_fn=lambda: (fr, {"backend": "cdp"}),
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        res2 = eng2.run("stop on fail", max_turns=3)
        self.assertFalse(res2.ok)
        self.assertEqual(res2.summary, "stop")
        self.assertEqual(fake_inp2.events, [])

    def test_isolated_backend_failure_never_falls_back_to_desktop(self) -> None:
        """Regression P0 #1: if VM/CDP/PID backend fails to start, run_realtime must fail closed (zero desktop capture/input)."""
        from fastcua.agent import Agent

        cfg = Config(home=Path("/tmp/fastcua_test_fail_closed"), save_screenshots=False)
        agent = Agent(cfg, verbose=False)
        desktop_input_called = {"n": 0}
        desktop_capture_called = {"n": 0}

        class _BoomInput:
            hold = 0.008

            def __getattr__(self, name):
                def _fail(*a, **kw):
                    desktop_input_called["n"] += 1
                    raise AssertionError(f"desktop input.{name} should never be called")
                return _fail

        agent.input = _BoomInput()

        class _FailingBackend:
            def __init__(self, *a, **kw) -> None:
                pass

            def __enter__(self):
                raise ConnectionError("VM unreachable")

            def __exit__(self, *exc):
                pass

        with mock.patch("fastcua.vm_backend.VMClientBackend", _FailingBackend), \
             mock.patch("fastcua.realtime.capture_active_window", side_effect=lambda: desktop_capture_called.__setitem__("n", desktop_capture_called["n"] + 1)):
            # Explicit --vm-name under default auto mode must fail closed
            with self.assertRaises(RuntimeError) as ctx:
                agent.run_realtime("run test", vm_name="nonexistent-vm", preview=False)
            self.assertIn("refusing to fall back to local desktop", str(ctx.exception))

        self.assertEqual(desktop_input_called["n"], 0)
        self.assertEqual(desktop_capture_called["n"], 0)

    def test_realtime_background_mode_and_preview_updates(self) -> None:
        updates: list[dict] = []

        class _MockPreview:
            def update(self, frame_jpeg, **kw):
                updates.append({"has_jpg": bool(frame_jpeg), **kw})

        cfg = Config(home=Path("/tmp/fastcua_test_bg"), save_screenshots=False)
        safety = Safety(failsafe_corner=True, pause_on_user_input=True, confirm_dangerous=False)
        fake_inp = _FakeInput()
        fr = Frame(np.full((200, 320, 3), 50, dtype=np.uint8), 0.0, 0.0, 1.0)

        turns_seen = {"n": 0}

        def fake_stream(_msgs):
            turns_seen["n"] += 1
            if turns_seen["n"] == 1:
                self.assertFalse(safety.pause_on_user_input)
                self.assertFalse(safety.failsafe_corner)
                yield "«click!500,500»"
            else:
                yield '«done!"ok"»'

        eng = RealtimeEngine(
            cfg,
            inp=fake_inp,
            safety=safety,
            stream_fn=fake_stream,
            capture_fn=lambda: (fr, {"backend": "cdp"}),
            preview=_MockPreview(),
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        res = eng.run("test bg", max_turns=5)
        self.assertTrue(res.ok)
        self.assertTrue(safety.pause_on_user_input)
        self.assertTrue(safety.failsafe_corner)
        self.assertTrue(len(updates) >= 2)
        clicked_updates = [u for u in updates if u.get("click")]
        self.assertEqual(len(clicked_updates), 1)
        self.assertEqual(clicked_updates[0]["cursor"], (0.5, 0.5))
        self.assertEqual(clicked_updates[0]["backend"], "cdp")


class TestRoutingAndCLI(unittest.TestCase):
    def test_cli_parses_all_new_flags_and_secure_defaults(self) -> None:
        from fastcua.cli import _build_parser
        p = _build_parser()

        a0 = p.parse_args(["live", "打开 github.com 搜索 fastcua"])
        self.assertIsNone(a0.backend)
        self.assertIsNone(a0.preview)

        a0_off = p.parse_args(["live", "普通任务", "--no-preview"])
        self.assertIs(a0_off.preview, False)

        sample_url = "https://" + "example.com"
        a1 = p.parse_args(["live", "buy ticket", "--backend", "cdp", "--url", sample_url, "--preview", "--headless"])
        self.assertEqual(a1.backend, "cdp")
        self.assertTrue(a1.preview)
        self.assertTrue(a1.headless)

        a2 = p.parse_args(["live", "render cube", "--backend", "pid", "--app", "Blender", "--virtual-display", "--preview"])
        self.assertEqual(a2.backend, "pid")
        self.assertEqual(a2.app, "Blender")
        self.assertTrue(a2.virtual_display)

        a3 = p.parse_args(["live", "test app", "--backend", "vm", "--vm-name", "macos-box", "--vm-token", "t123", "--preview"])
        self.assertEqual(a3.backend, "vm")
        self.assertEqual(a3.vm_name, "macos-box")
        self.assertEqual(a3.vm_token, "t123")

        # Regression P0 #2: vm-agent defaults to 127.0.0.1 and accepts --token
        a4_default = p.parse_args(["vm-agent"])
        self.assertEqual(a4_default.host, "127.0.0.1")
        self.assertEqual(a4_default.port, 8765)
        self.assertIsNone(a4_default.token)

        a4 = p.parse_args(["vm-agent", "--host", "0.0.0.0", "--port", "9000", "--token", "secret"])
        self.assertEqual(a4.cmd, "vm-agent")
        self.assertEqual(a4.host, "0.0.0.0")
        self.assertEqual(a4.port, 9000)
        self.assertEqual(a4.token, "secret")

    def test_auto_select_backend_by_task_intent_and_regressions(self) -> None:
        # Domain in task -> cdp with extracted URL
        c1 = auto_select_backend("去 github.com 搜一下 fastcua", installed_apps=[])
        self.assertEqual(c1.backend, "cdp")
        self.assertEqual(c1.url, "https://" + "github.com")

        # Regression P2 #10: full subdomain preserved
        c_sub = auto_select_backend("open docs.python.org/3/library/re.html", installed_apps=[])
        self.assertEqual(c_sub.backend, "cdp")
        self.assertEqual(c_sub.url, "https://" + "docs.python.org/3/library/re.html")

        # Web keyword -> cdp
        c2 = auto_select_backend("打开B站看最新视频", installed_apps=[])
        self.assertEqual(c2.backend, "cdp")

        # Native app -> pid
        c3 = auto_select_backend("用 Blender 导出当前模型", installed_apps=[])
        self.assertEqual(c3.backend, "pid")
        self.assertEqual(c3.app, "Blender")

        # Chinese app alias -> pid
        c4 = auto_select_backend("在备忘录里新建一条购物清单", installed_apps=[])
        self.assertEqual(c4.backend, "pid")
        self.assertEqual(c4.app, "Notes")

        # Dynamically discovered /Applications app -> pid
        c5 = auto_select_backend("打开 DaVinci Resolve 导出时间线", installed_apps=["DaVinci Resolve"])
        self.assertEqual(c5.backend, "pid")
        self.assertEqual(c5.app, "DaVinci Resolve")

        # Browser search mentioning an app name stays on cdp
        c6 = auto_select_backend("在浏览器里搜索 Blender 教程", installed_apps=[])
        self.assertEqual(c6.backend, "cdp")

        # VM intent with configured VM -> vm
        c7 = auto_select_backend("在虚拟机沙盒里运行安装脚本", default_vm_name="macos-box", installed_apps=[])
        self.assertEqual(c7.backend, "vm")
        self.assertEqual(c7.vm_name, "macos-box")

        # Regression P1 #7: English substring false matches ("start" != "tart", "volume" != "lume")
        c_start = auto_select_backend("start the stopwatch now", default_vm_name="macos-box", installed_apps=[])
        self.assertEqual(c_start.backend, "desktop")
        c_vol = auto_select_backend("turn up the volume slider", default_vm_name="macos-box", installed_apps=[])
        self.assertEqual(c_vol.backend, "desktop")

        # Regression P1 #7: explicit --vm-name must NOT be overridden by default_vm_url
        default_url = "http://" + "10.0.0.2:8765"
        c_vm_exp = auto_select_backend(
            "run test",
            backend="vm",
            vm_name="box-b",
            default_vm_url=default_url,
            installed_apps=[],
        )
        self.assertEqual(c_vm_exp.vm_name, "box-b")
        self.assertIsNone(c_vm_exp.vm_url)
        self.assertFalse(c_vm_exp.auto)

        # Regression P1 #8: --region / --full routes auto to desktop & rejects explicit isolated backend
        c_reg = auto_select_backend("打开 github.com", region=Rect(0, 0, 400, 400), installed_apps=[])
        self.assertEqual(c_reg.backend, "desktop")
        c_full = auto_select_backend("用 Blender 渲染", full=True, installed_apps=[])
        self.assertEqual(c_full.backend, "desktop")
        with self.assertRaises(ValueError):
            auto_select_backend("test", backend="cdp", region=Rect(0, 0, 400, 400), installed_apps=[])
        with self.assertRaises(ValueError):
            auto_select_backend("test", backend="vm", full=True, installed_apps=[])

        # Regression P1 #8: Aim Trainer / Human Benchmark default to desktop (not CDP)
        c_aim = auto_select_backend("play aim trainer and click all targets", installed_apps=[])
        self.assertEqual(c_aim.backend, "desktop")
        c_hb = auto_select_backend("human benchmark reaction test", installed_apps=[])
        self.assertEqual(c_hb.backend, "desktop")

        # Generic screen task -> desktop
        c8 = auto_select_backend("点击屏幕上所有蓝色圆点", installed_apps=[])
        self.assertEqual(c8.backend, "desktop")

        # Config defaults: backend=auto, preview=True
        cfg = Config()
        self.assertEqual(cfg.realtime_backend, "auto")
        self.assertTrue(cfg.realtime_preview)


class TestRound2Regressions(unittest.TestCase):
    def test_p0_explicit_vm_and_flag_precedence_and_fail_closed(self) -> None:
        """Round 2 P0: default_backend=desktop + --vm-url picks vm; VM intent without VM fails; flags never silently drop to desktop."""
        from fastcua.agent import Agent

        # 1. FASTCUA_REALTIME_BACKEND=desktop + CLI --vm-url (backend omitted) -> vm
        vm_endpoint = "http://" + "127.0.0.1:8765"
        c_override = auto_select_backend(
            "点一下屏幕",
            backend=None,
            default_backend="desktop",
            vm_url=vm_endpoint,
            installed_apps=[],
        )
        self.assertEqual(c_override.backend, "vm")
        self.assertEqual(c_override.vm_url, vm_endpoint)

        # 2. Explicit --backend desktop + --vm-url -> conflict ValueError
        with self.assertRaises(ValueError):
            auto_select_backend("点一下", backend="desktop", vm_url=vm_endpoint, installed_apps=[])

        # 3. Auto without configured VM + VM intent -> ValueError (never local pid or desktop)
        with self.assertRaises(ValueError):
            auto_select_backend("在虚拟机里打开终端", installed_apps=[])
        with self.assertRaises(ValueError):
            auto_select_backend("在虚拟机里操作", installed_apps=[])

        # 4. --headless forces cdp; --virtual-display forces pid or errors if no app
        c_hl = auto_select_backend("检查当前页面", headless=True, installed_apps=[])
        self.assertEqual(c_hl.backend, "cdp")
        c_vd = auto_select_backend("在终端跑测试", virtual_display=True, installed_apps=[])
        self.assertEqual(c_vd.backend, "pid")
        self.assertEqual(c_vd.app, "Terminal")
        with self.assertRaises(ValueError):
            auto_select_backend("随便点一下", virtual_display=True, installed_apps=[])

        # 5. Conflicting flags raise ValueError
        with self.assertRaises(ValueError):
            auto_select_backend("test", headless=True, virtual_display=True, installed_apps=[])
        with self.assertRaises(ValueError):
            auto_select_backend("test", backend="pid", app="Notes", headless=True, installed_apps=[])

        # 6. End-to-end Agent.run_realtime: verifies final backend passed to engine & zero desktop calls on error
        cfg = Config(home=Path("/tmp/fastcua_test_r2_p0"), save_screenshots=False, realtime_backend="desktop")
        agent = Agent(cfg, verbose=False)
        desktop_touched = {"n": 0}

        class _GuardInput:
            hold = 0.008

            def __getattr__(self, name):
                def _boom(*a, **kw):
                    desktop_touched["n"] += 1
                    raise AssertionError(f"local desktop input.{name} must not run")
                return _boom

        agent.input = _GuardInput()
        seen_vm_urls: list[str] = []
        seen_engine_backends: list[str] = []

        class _StubVM:
            def __init__(self, vm_url=None, **kw):
                seen_vm_urls.append(str(vm_url))
                self.input = _FakeInput()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def capture(self):
                return Frame(np.zeros((80, 120, 3), dtype=np.uint8), 0.0, 0.0, 1.0), {"backend": "vm"}

        class _StubEngine:
            def __init__(self, cfg, **kw):
                seen_engine_backends.append(kw.get("backend_name", ""))

            def run(self, task, **kw):
                return types.SimpleNamespace(ok=True, summary="ok")

        with mock.patch("fastcua.vm_backend.VMClientBackend", _StubVM), \
             mock.patch("fastcua.realtime.RealtimeEngine", _StubEngine), \
             mock.patch("fastcua.realtime.capture_active_window", side_effect=lambda: desktop_touched.__setitem__("n", desktop_touched["n"] + 1)):
            ok = agent.run_realtime("点一下", vm_url=vm_endpoint, preview=False)
            self.assertTrue(ok)
            self.assertEqual(seen_vm_urls, [vm_endpoint])
            self.assertEqual(seen_engine_backends, ["vm"])

            # Error path: auto + VM task without configured VM must fail before touching desktop
            agent.cfg.realtime_backend = "auto"
            with self.assertRaises(ValueError):
                agent.run_realtime("在虚拟机里打开终端", preview=False)

        self.assertEqual(desktop_touched["n"], 0)

    def test_p1_1_cdp_attach_dedicated_tab_and_strict_navigation(self) -> None:
        """Round 2 P1 #1: attaching creates a dedicated tab and raises on navigation failure / errorText / chrome-error."""
        closed_urls: list[str] = []
        opened_urls: list[str] = []
        fake_new_ws = "ws://" + "127.0.0.1:9222/devtools/page/NEW_TAB"
        fake_old_ws = "ws://" + "127.0.0.1:9222/devtools/page/OLD_TAB"

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._p = payload

            def read(self) -> bytes:
                return self._p

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

        def _fake_urlopen(req, timeout=2.0):
            u = req.full_url if hasattr(req, "full_url") else str(req)
            if "/json/new" in u:
                opened_urls.append(u)
                return _FakeResp(json.dumps({"id": "NEW_TAB", "webSocketDebuggerUrl": fake_new_ws}).encode("utf-8"))
            if "/json/close/NEW_TAB" in u:
                closed_urls.append(u)
                return _FakeResp(b"Target is closing")
            raise AssertionError(f"unexpected url {u}")

        class _MockPersistent:
            def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                self.ws_url = ws_url
                self.closed = False

            def call(self, method: str, params: dict | None = None) -> dict:
                if method == "Page.navigate":
                    return {"frameId": "F1", "errorText": "net::ERR_NAME_NOT_RESOLVED"}
                return {}

            def close(self) -> None:
                self.closed = True

        target_url = "https://" + ".".join(("nonexistent", "invalid"))
        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9222, [{"webSocketDebuggerUrl": fake_old_ws}])), \
             mock.patch("fastcua.cdp_live.urllib.request.urlopen", side_effect=_fake_urlopen), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _MockPersistent):
            sess = CDPLiveSession(url=target_url, port=9222, show_cursor=False)
            with self.assertRaises(RuntimeError) as ctx:
                sess.start()
            self.assertIn("ERR_NAME_NOT_RESOLVED", str(ctx.exception))

        self.assertEqual(len(opened_urls), 1)
        self.assertEqual(len(closed_urls), 1)

        # Also verify chrome-error:// detection in navigate()
        class _ErrPageCDP:
            def call(self, method: str, params: dict | None = None) -> dict:
                if method == "Page.navigate":
                    return {"frameId": "F1"}
                if method == "Runtime.evaluate":
                    return {"result": {"value": json.dumps({"rs": "complete", "href": "chrome-error://chromewebdata/"})}}
                return {}

            def close(self) -> None:
                pass

        sess2 = CDPLiveSession(cdp_client=_ErrPageCDP(), show_cursor=False)
        sess2.start()
        with self.assertRaises(RuntimeError) as ctx2:
            sess2.navigate(target_url, timeout_s=1.0)
        self.assertIn("chrome-error://", str(ctx2.exception))

    def test_p1_2_domain_extraction_boundaries_emails_ports_and_tlds(self) -> None:
        """Round 2 P1 #2: no truncation of filenames/TLDs; preserve co.uk, ports, paths; reject emails."""
        # Filenames must NOT be truncated to .co
        c_cfg = auto_select_backend("在终端打开 app" + "." + "config", installed_apps=[])
        self.assertEqual(c_cfg.backend, "pid")
        self.assertEqual(c_cfg.app, "Terminal")
        self.assertIsNone(c_cfg.url)

        # Unrecognized TLD must NOT be truncated to .com
        c_comp = auto_select_backend("打开 " + ".".join(("example", "company")), installed_apps=[])
        self.assertEqual(c_comp.backend, "desktop")
        self.assertIsNone(c_comp.url)

        # Multi-part TLD preserved intact
        host_uk = ".".join(("example", "co", "uk"))
        c_uk = auto_select_backend(f"打开 {host_uk}", installed_apps=[])
        self.assertEqual(c_uk.backend, "cdp")
        self.assertEqual(c_uk.url, f"https://{host_uk}")

        # Port + path preserved intact
        host_com = ".".join(("example", "com"))
        c_port = auto_select_backend(f"打开 {host_com}:8080/test", installed_apps=[])
        self.assertEqual(c_port.backend, "cdp")
        self.assertEqual(c_port.url, f"https://{host_com}:8080/test")

        # Email address must NOT route to CDP
        c_email = auto_select_backend(f"在备忘录写 alice@{host_com}", installed_apps=[])
        self.assertEqual(c_email.backend, "pid")
        self.assertEqual(c_email.app, "Notes")
        self.assertIsNone(c_email.url)

    def test_p1_3_cdp_site_entry_url_and_blink_edit_commands(self) -> None:
        """Round 2 P1 #3: site keywords populate entry URL; explicit --backend cdp extracts URL; Cmd+A sends selectAll."""
        c_bili = auto_select_backend("打开B站看最新视频", installed_apps=[])
        self.assertEqual(c_bili.backend, "cdp")
        self.assertEqual(c_bili.url, "https://" + ".".join(("www", "bilibili", "com")))

        host_com = ".".join(("example", "com"))
        c_exp = auto_select_backend(f"访问 {host_com}/docs", backend="cdp", installed_apps=[])
        self.assertEqual(c_exp.backend, "cdp")
        self.assertEqual(c_exp.url, f"https://{host_com}/docs")

        # CDPInput.hotkey attaches Blink editing commands for Cmd+A and Shift+Cmd+Z
        fake = _FakeCDP()
        inp = CDPInput(fake, show_cursor=False)
        inp.hotkey("cmd", "a")
        inp.hotkey("cmd", "shift", "z")
        key_downs = [p for m, p in fake.calls if m == "Input.dispatchKeyEvent" and p.get("type") in ("keyDown", "rawKeyDown")]
        self.assertTrue(any(p.get("key") == "a" and p.get("commands") == ["selectAll"] for p in key_downs))
        self.assertTrue(any(p.get("key") == "z" and p.get("commands") == ["redo"] for p in key_downs))

    def test_p2_1_wait_change_ms_works_with_background_capture(self) -> None:
        """Round 2 P2 #1: _wait_brief_change polls custom capture_fn in background mode."""
        from fastcua.stability import thumb

        cfg = Config(home=Path("/tmp/fastcua_test_r2_wait"), save_screenshots=False)
        fr0 = Frame(np.zeros((100, 160, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
        fr1 = Frame(np.full((100, 160, 3), 240, dtype=np.uint8), 0.0, 0.0, 1.0)
        calls = {"n": 0}

        def _cap():
            calls["n"] += 1
            return (fr0 if calls["n"] < 3 else fr1), {"backend": "cdp"}

        eng = RealtimeEngine(
            cfg,
            inp=_FakeInput(),
            safety=Safety(False, False, False),
            capture_fn=_cap,
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        changed = eng._wait_brief_change(thumb(fr0), None, max_wait_ms=200.0)
        self.assertTrue(changed)
        self.assertGreaterEqual(calls["n"], 3)

        # Unchanged frame times out and returns False
        eng_static = RealtimeEngine(
            cfg,
            inp=_FakeInput(),
            safety=Safety(False, False, False),
            capture_fn=lambda: (fr0, {"backend": "cdp"}),
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        self.assertFalse(eng_static._wait_brief_change(thumb(fr0), None, max_wait_ms=30.0))

    def test_p2_2_vm_client_refuses_plaintext_http_on_non_loopback_by_default(self) -> None:
        """Round 2 P2 #2: non-loopback plaintext HTTP is rejected unless allow_insecure_http=True."""
        remote_http = "http://" + "192.168.64.5:8765"
        remote_https = "https://" + "192.168.64.5:8765"
        local_http = "http://" + "127.0.0.1:8765"

        with self.assertRaises(ValueError):
            VMClientBackend(vm_url=remote_http, token="tok")

        # Auto-discovered LAN IP via vm_name is also blocked without allow_insecure_http
        with mock.patch("fastcua.vm_backend.discover_vm_ip", return_value="192.168.64.9"):
            with self.assertRaises(ValueError):
                VMClientBackend(vm_name="macos-box", token="tok")
            cli_opt = VMClientBackend(vm_name="macos-box", token="tok", allow_insecure_http=True)
            self.assertTrue(cli_opt.allow_insecure_http)
            cli_opt.close()

        # Loopback HTTP and remote HTTPS are allowed by default
        cli_lo = VMClientBackend(vm_url=local_http)
        cli_lo.close()
        cli_tls = VMClientBackend(vm_url=remote_https, token="tok")
        cli_tls.close()


class TestRound3Regressions(unittest.TestCase):
    def test_p0_vm_intent_blocks_env_defaults_and_local_flags_plus_unified_vm_validation(self) -> None:
        """Round 3 P0: VM task never falls to local desktop/pid under env defaults or conflicting flags; vm_url/vm_name mutually exclusive."""
        from fastcua.agent import Agent

        # 1. All local defaults / flags must reject VM-execution task when no VM is configured
        for kw in (
            {"default_backend": "auto"},
            {"default_backend": "desktop"},
            {"default_backend": "pid"},
            {"default_backend": "auto", "app": "Terminal"},
            {"default_backend": "auto", "full": True},
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {kw}"):
                auto_select_backend("在虚拟机里打开终端", installed_apps=[], **kw)

        # 2. Informational/search VM queries must NOT be blocked as VM execution
        c_tut = auto_select_backend("在浏览器搜索 VM 教程", installed_apps=[])
        self.assertEqual(c_tut.backend, "cdp")
        c_docs = auto_select_backend("search lume docs on browser", installed_apps=[])
        self.assertEqual(c_docs.backend, "cdp")

        # 3. --vm-url and --vm-name are mutually exclusive
        vm_endpoint = "http://" + "127.0.0.1:8765"
        with self.assertRaises(ValueError):
            auto_select_backend("test", vm_url=vm_endpoint, vm_name="macos-box", installed_apps=[])

        # 4. Explicit --backend vm with only --vm-token (no url/name) is rejected identically to implicit mode
        with self.assertRaises(ValueError):
            auto_select_backend("test", backend="vm", vm_token="tok", installed_apps=[])
        with self.assertRaises(ValueError):
            auto_select_backend("test", vm_token="tok", installed_apps=[])

        # 5. End-to-end Agent.run_realtime with FASTCUA_REALTIME_BACKEND=desktop + VM task fails before touching local desktop
        cfg = Config(home=Path("/tmp/fastcua_test_r3_p0"), save_screenshots=False, realtime_backend="desktop")
        agent = Agent(cfg, verbose=False)
        touched = {"n": 0}
        with mock.patch("fastcua.realtime.capture_active_window", side_effect=lambda: touched.__setitem__("n", touched["n"] + 1)):
            with self.assertRaises(ValueError):
                agent.run_realtime("在虚拟机里打开终端", preview=False)
            with self.assertRaises(ValueError):
                agent.run_realtime("在虚拟机里打开终端", app="Terminal", preview=False)
            with self.assertRaises(ValueError):
                agent.run_realtime("在虚拟机里打开终端", full=True, preview=False)
        self.assertEqual(touched["n"], 0)

    def test_p1_2_dedicated_tab_failure_refuses_to_hijack_existing_tab(self) -> None:
        """Round 3 P1 #2: when /json/new fails on existing CDP port, abort without touching existing tab."""
        ws_opened: list[str] = []
        old_ws = "ws://" + "127.0.0.1:9222/devtools/page/USER_FIXTURE_TAB"

        class _BoomWS:
            def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                ws_opened.append(ws_url)
                raise AssertionError(f"must never connect to existing tab {ws_url}")

        target_url = "https://" + ".".join(("example", "com"))
        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9222, [{"id": "USER_FIXTURE_TAB", "webSocketDebuggerUrl": old_ws}])), \
             mock.patch("fastcua.cdp_live.urllib.request.urlopen", side_effect=OSError("tab creation disabled")), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _BoomWS):
            sess = CDPLiveSession(url=target_url, port=9222, show_cursor=False)
            with self.assertRaises(RuntimeError) as ctx:
                sess.start()
            self.assertIn("refusing to hijack", str(ctx.exception))
        self.assertEqual(ws_opened, [])

        # Explicit target_id allows intentional reuse of that specific tab
        reused_ws: list[str] = []

        class _OkCDP:
            def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                reused_ws.append(ws_url)

            def call(self, method: str, params: dict | None = None) -> dict:
                if method == "Runtime.evaluate":
                    return {"result": {"value": json.dumps({"rs": "complete", "href": target_url})}}
                return {}

            def close(self) -> None:
                pass

        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9222, [{"id": "USER_FIXTURE_TAB", "webSocketDebuggerUrl": old_ws}])), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _OkCDP):
            with CDPLiveSession(url=target_url, port=9222, target_id="USER_FIXTURE_TAB", show_cursor=False):
                pass
        self.assertEqual(reused_ws, [old_ws])

    def test_p1_3_owned_chrome_uses_same_strict_navigate_and_rejects_empty_eval(self) -> None:
        """Round 3 P1 #3: newly launched Chrome starts on about:blank, calls navigate(), and fails on non-string eval."""
        launched_cmds: list[list[str]] = []
        nav_urls: list[str] = []
        fake_ws = "ws://" + "127.0.0.1:9333/devtools/page/OWNED1"
        target_url = "https://" + ".".join(("example", "com"))

        class _FakeProc:
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

        class _NonStringEvalCDP:
            def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                self.closed = False

            def call(self, method: str, params: dict | None = None) -> dict:
                if method == "Page.navigate":
                    nav_urls.append(str((params or {}).get("url") or ""))
                    return {"frameId": "F1"}
                if method == "Runtime.evaluate":
                    return {}  # missing result.value must NOT be treated as success
                return {}

            def close(self) -> None:
                self.closed = True

        def _fake_popen(cmd, **kw):
            launched_cmds.append(list(cmd))
            return _FakeProc()

        with mock.patch("fastcua.cdp_live.find_chromium_binary", return_value="/fake/chrome"), \
             mock.patch("fastcua.cdp_live.pick_free_port", return_value=9333), \
             mock.patch("fastcua.cdp_live.subprocess.Popen", side_effect=_fake_popen), \
             mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9333, [{"id": "F1", "webSocketDebuggerUrl": fake_ws}])), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _NonStringEvalCDP):
            sess = CDPLiveSession(url=target_url, show_cursor=False)
            orig_nav = sess.navigate
            sess.navigate = lambda u, timeout_s=0.25: orig_nav(u, timeout_s=0.25)
            with self.assertRaises(RuntimeError) as ctx:
                sess.start()
            self.assertIn("did not complete", str(ctx.exception))

        self.assertEqual(len(launched_cmds), 1)
        self.assertEqual(launched_cmds[0][-1], "about:blank")
        self.assertEqual(launched_cmds[0].count("--use-mock-keychain"), int(sys.platform == "darwin"))
        self.assertEqual(nav_urls, [target_url])

    def test_p1_4_script_filenames_paste_urls_queries_and_cjk_boundaries(self) -> None:
        """Round 3 P1 #4: .sh scripts & pasted URLs stay on native apps; query params preserved; CJK not merged into URL."""
        c_sh1 = auto_select_backend("在终端运行 build" + "." + "sh", installed_apps=[])
        self.assertEqual(c_sh1.backend, "pid")
        self.assertEqual(c_sh1.app, "Terminal")

        c_sh2 = auto_select_backend("用终端执行 test" + "." + "sh", installed_apps=[])
        self.assertEqual(c_sh2.backend, "pid")
        self.assertEqual(c_sh2.app, "Terminal")

        host_com = ".".join(("example", "com"))
        c_paste = auto_select_backend(f"在备忘录粘贴 https://{host_com}", installed_apps=[])
        self.assertEqual(c_paste.backend, "pid")
        self.assertEqual(c_paste.app, "Notes")

        www_host = ".".join(("www", "example", "com"))
        c_query = auto_select_backend(f"访问 {www_host}?tab=1", installed_apps=[])
        self.assertEqual(c_query.backend, "cdp")
        self.assertEqual(c_query.url, f"https://{www_host}?tab=1")

        c_cjk = auto_select_backend(f"打开 https://{host_com}然后点按钮", installed_apps=[])
        self.assertEqual(c_cjk.backend, "cdp")
        self.assertEqual(c_cjk.url, f"https://{host_com}")

    def test_p1_5_generic_browser_search_default_url_and_ril_goto(self) -> None:
        """Round 3 P1 #5: generic browser search gets default_cdp_url and RIL «goto!» invokes navigate_fn."""
        from fastcua.ril import build_ril_system_prompt, parse_ril

        default_entry = "https://" + ".".join(("www", "google", "com"))
        c_search = auto_select_backend("在浏览器里搜索 Blender 教程", default_cdp_url=default_entry, installed_apps=[])
        self.assertEqual(c_search.backend, "cdp")
        self.assertEqual(c_search.url, default_entry)

        dest_url = "https://" + ".".join(("example", "org")) + "/search"
        acts = parse_ril(f'«goto!"{dest_url}"»«done!»')
        self.assertEqual([a.op for a in acts], ["goto", "done"])
        self.assertEqual(acts[0].text, dest_url)
        self.assertIn("goto", build_ril_system_prompt("rel1000", allow_goto=True))

        nav_called: list[str] = []
        cfg = Config(home=Path("/tmp/fastcua_test_r3_goto"), save_screenshots=False)
        fr = Frame(np.zeros((100, 160, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
        eng = RealtimeEngine(
            cfg,
            inp=_FakeInput(),
            safety=Safety(False, False, False),
            stream_fn=lambda _m: iter([f'«goto!"{dest_url}"»«done!»']),
            capture_fn=lambda: (fr, {"backend": "cdp"}),
            navigate_fn=nav_called.append,
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        res = eng.run("go to search page", max_turns=2)
        self.assertTrue(res.ok)
        self.assertEqual(nav_called, [dest_url])

    def test_p2_1_resolve_app_pid_preserves_bundle_id_and_strips_only_suffix_app(self) -> None:
        """Round 3 P2 #1: com.apple.Terminal must not be corrupted by .replace('.app', '')."""
        from fastcua.bg_macos import resolve_app_pid

        class _FakeApp:
            def __init__(self, pid: int, bundle: str, loc: str) -> None:
                self._pid = pid
                self._bundle = bundle
                self._loc = loc

            def bundleIdentifier(self):
                return self._bundle

            def localizedName(self):
                return self._loc

            def executableURL(self):
                return None

            def processIdentifier(self):
                return self._pid

        fake_apps = [
            _FakeApp(1001, "com.apple.Terminal", "Terminal"),
            _FakeApp(1002, "com.example.TerminalHelper", "Terminal Helper"),
        ]
        fake_ws = types.SimpleNamespace(runningApplications=lambda: fake_apps)
        fake_appkit = types.ModuleType("AppKit")
        fake_appkit.NSWorkspace = types.SimpleNamespace(sharedWorkspace=lambda: fake_ws)

        with mock.patch.dict(sys.modules, {"AppKit": fake_appkit}):
            self.assertEqual(resolve_app_pid("com.apple.Terminal", launch=False), 1001)
            self.assertEqual(resolve_app_pid("Terminal.app", launch=False), 1001)
            self.assertEqual(resolve_app_pid("Terminal", launch=False), 1001)


class TestRound4Regressions(unittest.TestCase):
    def test_p0_vm_full_phrase_spaced_vm_and_browser_search_distinction(self) -> None:
        """Round 4 P0: virtual machine / spaced VM with lookup/doc words route to vm; browser search about VM routes to cdp."""
        guest_url = "https://" + ".".join(("guest", "invalid"))
        vm_tasks = (
            "Open Terminal in the virtual machine",
            "在 VM 里查找文件",
            "在 VM 里打开终端查看文档",
        )
        for task in vm_tasks:
            with self.assertRaises(ValueError, msg=f"must fail closed without VM config: {task}"):
                auto_select_backend(task, installed_apps=[])
            c = auto_select_backend(task, default_vm_url=guest_url, installed_apps=[])
            self.assertEqual(c.backend, "vm", msg=task)
            self.assertEqual(c.vm_url, guest_url)

        # Browser search asking how to install software in a VM must stay on CDP
        c_search = auto_select_backend("在浏览器搜索如何在虚拟机里安装软件", installed_apps=[])
        self.assertEqual(c_search.backend, "cdp")

        # Executing inside a VM to open a browser and search still routes to VM
        c_vm_browser = auto_select_backend("在虚拟机里打开浏览器搜索天气", default_vm_url=guest_url, installed_apps=[])
        self.assertEqual(c_vm_browser.backend, "vm")

    def test_p1_2_url_substrings_do_not_trigger_app_or_vm_routing(self) -> None:
        """Round 4 P1 #2: mail/notes/word/vm inside URLs must not hijack routing away from CDP."""
        host_base = ".".join(("example", "com"))
        scheme = "https"
        cases = (
            (f"打开 {scheme}://mail.{host_base} 输入邮箱地址", f"{scheme}://mail.{host_base}"),
            (f"打开 {scheme}://{host_base}/notes 并输入 hello", f"{scheme}://{host_base}/notes"),
            (f"打开 {scheme}://word.{host_base} 输入账号", f"{scheme}://word.{host_base}"),
            (f"打开 {scheme}://{host_base}/vm", f"{scheme}://{host_base}/vm"),
        )
        for task, expected_url in cases:
            c = auto_select_backend(task, installed_apps=[])
            self.assertEqual(c.backend, "cdp", msg=task)
            self.assertEqual(c.url, expected_url, msg=task)

        # Control: pasting URL into Notes stays on pid
        c_paste = auto_select_backend(f"在备忘录粘贴 {scheme}://{host_base}", installed_apps=[])
        self.assertEqual(c_paste.backend, "pid")
        self.assertEqual(c_paste.app, "Notes")

    def test_p1_3_rejected_goto_aborts_trailing_actions_and_done(self) -> None:
        """Round 4 P1 #3: invalid or unsupported goto aborts remaining batch actions and never reports ok=True."""
        cfg = Config(home=Path("/tmp/fastcua_test_r4_goto_abort"), save_screenshots=False)
        fr = Frame(np.zeros((100, 160, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
        bad_target = ".".join(("example", "org"))

        # Case 1: invalid goto URL (missing scheme)
        fake_inp1 = _FakeInput()
        nav_called: list[str] = []
        eng1 = RealtimeEngine(
            cfg,
            inp=fake_inp1,
            safety=Safety(False, False, False),
            stream_fn=lambda _m: iter([f'«goto!"{bad_target}"»«click!500,500»«done!»']),
            capture_fn=lambda: (fr, {"backend": "cdp"}),
            navigate_fn=nav_called.append,
            backend_name="cdp",
            background_mode=True,
            verbose=False,
        )
        res1 = eng1.run("bad goto", max_turns=1)
        self.assertFalse(res1.ok)
        self.assertEqual(nav_called, [])
        self.assertEqual(fake_inp1.events, [])

        # Case 2: goto on non-CDP backend (navigate_fn=None)
        fake_inp2 = _FakeInput()
        good_target = "https://" + bad_target
        eng2 = RealtimeEngine(
            cfg,
            inp=fake_inp2,
            safety=Safety(False, False, False),
            stream_fn=lambda _m: iter([f'«goto!"{good_target}"»«click!500,500»«done!»']),
            capture_fn=lambda: (fr, {"backend": "desktop"}),
            navigate_fn=None,
            backend_name="desktop",
            background_mode=True,
            verbose=False,
        )
        res2 = eng2.run("unsupported goto", max_turns=1)
        self.assertFalse(res2.ok)
        self.assertEqual(fake_inp2.events, [])

    def test_p1_4_unicode_url_paths_and_queries_preserved_without_merging_host_cjk(self) -> None:
        """Round 4 P1 #4: Chinese/Unicode paths and query values stay intact; CJK directly after host still terminates URL."""
        host_base = ".".join(("example", "com"))
        scheme = "https"

        c_path = auto_select_backend(f"访问 {scheme}://{host_base}/中文资料/导读", installed_apps=[])
        self.assertEqual(c_path.backend, "cdp")
        self.assertEqual(c_path.url, f"{scheme}://{host_base}/中文资料/导读")

        c_query = auto_select_backend(f"访问 {scheme}://{host_base}/search?q=重庆", installed_apps=[])
        self.assertEqual(c_query.backend, "cdp")
        self.assertEqual(c_query.url, f"{scheme}://{host_base}/search?q=重庆")

        c_cjk = auto_select_backend(f"打开 {scheme}://{host_base}然后点按钮", installed_apps=[])
        self.assertEqual(c_cjk.backend, "cdp")
        self.assertEqual(c_cjk.url, f"{scheme}://{host_base}")

    def test_p2_5_missing_target_id_refuses_to_launch_new_browser(self) -> None:
        """Round 4 P2 #5: explicit target_id not found on port raises RuntimeError without launching Chrome."""
        popen_called = {"n": 0}
        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(None, [])), \
             mock.patch("fastcua.cdp_live.subprocess.Popen", side_effect=lambda *a, **kw: popen_called.__setitem__("n", popen_called["n"] + 1)):
            sess = CDPLiveSession(port=12345, target_id="missing", headless=True, show_cursor=False)
            with self.assertRaises(RuntimeError) as ctx:
                sess.start()
            self.assertIn("missing", str(ctx.exception))
        self.assertEqual(popen_called["n"], 0)

    def test_edge_cases_blank_vm_urls_conflicting_defaults_and_exact_bundle_id(self) -> None:
        """Round 4 Edge Cases: blank VM URLs rejected, conflicting env defaults rejected, bundle ID exact match only."""
        from fastcua.bg_macos import resolve_app_pid

        guest_url = "https://" + ".".join(("guest", "invalid"))

        with self.assertRaises(ValueError):
            auto_select_backend("click", vm_url="   ", installed_apps=[])
        with self.assertRaises(ValueError):
            auto_select_backend("在虚拟机里打开终端", default_vm_url="   ", installed_apps=[])
        with self.assertRaises(ValueError):
            auto_select_backend("在虚拟机里打开终端", default_vm_url=guest_url, default_vm_name="box1", installed_apps=[])
        with self.assertRaises(ValueError):
            VMClientBackend(vm_url="   ")

        class _FakeApp:
            def __init__(self, pid: int, bundle: str, loc: str) -> None:
                self._pid = pid
                self._bundle = bundle
                self._loc = loc

            def bundleIdentifier(self):
                return self._bundle

            def localizedName(self):
                return self._loc

            def executableURL(self):
                return None

            def processIdentifier(self):
                return self._pid

        fake_apps = [_FakeApp(2002, "com.apple.TerminalHelper", "Terminal Helper")]
        fake_ws = types.SimpleNamespace(runningApplications=lambda: fake_apps)
        fake_appkit = types.ModuleType("AppKit")
        fake_appkit.NSWorkspace = types.SimpleNamespace(sharedWorkspace=lambda: fake_ws)

        with mock.patch.dict(sys.modules, {"AppKit": fake_appkit}):
            with self.assertRaises(RuntimeError):
                resolve_app_pid("com.apple.Terminal", launch=False)


class TestAgentBackgroundSessionAndPreview(unittest.TestCase):
    def test_cdp_dom_ax_nodes_page_info_text_and_ops(self) -> None:
        sample_url = "https://" + ".".join(("example", "com", "search"))
        dom_ax_payload = [
            {
                "role": "AXSearchField",
                "title": "Search",
                "desc": "Search input",
                "placeholder": "Type here",
                "value": "",
                "ident": "q",
                "enabled": True,
                "rect": [100, 80, 300, 36],
            },
            {
                "role": "AXTextField",
                "title": "Password",
                "desc": "Password",
                "placeholder": "",
                "value": "",  # masked in JS
                "ident": "pwd",
                "enabled": True,
                "rect": [100, 130, 300, 36],
            },
            {
                "role": "AXStaticText",
                "title": "AWS Cloud",
                "desc": "",
                "placeholder": "",
                "value": "",
                "ident": "",
                "enabled": True,
                "rect": [100, 200, 200, 28],
            },
        ]

        class _RichCDP(_FakeCDP):
            def __init__(self) -> None:
                super().__init__()
                self.href = sample_url

            def call(self, method: str, params: dict | None = None) -> dict:
                self.calls.append((method, params or {}))
                if method == "Page.captureScreenshot":
                    return {"data": self._jpg_b64}
                if method == "Page.getLayoutMetrics":
                    return {"cssVisualViewport": {"clientWidth": 640, "clientHeight": 400}}
                if method == "Page.navigate":
                    self.href = (params or {}).get("url") or self.href
                    return {}
                if method == "Runtime.evaluate":
                    expr = (params or {}).get("expression", "")
                    if "document.querySelectorAll" in expr and "maxTotal" in expr:
                        return {"result": {"value": dom_ax_payload}}
                    if "el.click()" in expr:
                        return {"result": {"value": {"ok": True, "tag": "button", "text": "Go"}}}
                    if "readyState" in expr:
                        return {"result": {"value": json.dumps({"rs": "complete", "href": self.href})}}
                    if "document.title" in expr:
                        return {"result": {"value": json.dumps({"title": "Search Page", "url": self.href})}}
                    if "innerText" in expr:
                        return {"result": {"value": "Welcome to AWS Cloud"}}
                    return {"result": {"value": None}}
                return {}

        with CDPLiveSession(cdp_client=_RichCDP(), show_cursor=False) as sess:
            pinfo = sess.page_info()
            self.assertEqual(pinfo["title"], "Search Page")
            self.assertEqual(pinfo["url"], sample_url)
            self.assertIn("AWS Cloud", sess.page_text())

            fr, info = sess.capture()
            self.assertEqual(info["app"], "Chrome (CDP)")
            self.assertEqual(info["bundle"], "fastcua.cdp")
            self.assertEqual(info["window_title"], "Search Page")
            self.assertEqual(info["url"], sample_url)
            self.assertTrue(sess.is_alive())

            nodes = sess.dom_ax_nodes()
            self.assertEqual(len(nodes), 3)
            self.assertEqual(nodes[0].role, "AXSearchField")
            self.assertEqual(nodes[0].rect, Rect(100, 80, 300, 36))
            self.assertEqual(nodes[1].value, "")
            self.assertEqual(nodes[2].role, "AXStaticText")

            ok_clk, msg_clk = sess.run_cdp_op("click", text="Go")
            self.assertTrue(ok_clk)
            self.assertIn("clicked button", msg_clk)

    def test_background_session_auto_routing_defaults_and_no_fallback(self) -> None:
        from fastcua.session import BackgroundSession

        started_sessions: list[dict] = []
        preview_updates: list[dict] = []

        class _MockCDPSess:
            def __init__(self, **kw) -> None:
                self.url = kw.get("url", "about:blank")
                self.port = kw.get("port") or 9333
                self.headless = kw.get("headless", True)
                started_sessions.append(kw)
                self.input = _FakeInput()
                self._closed = False

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._closed = True

            def is_alive(self) -> bool:
                return not self._closed

            def capture(self):
                fr = Frame(np.zeros((200, 320, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
                return fr, {"backend": "cdp", "app": "Chrome (CDP)", "bundle": "fastcua.cdp", "window_title": "Search", "url": self.url, "window_rect": fr.screen_rect}

        class _MockPreview:
            def __init__(self, *, on_stop=None, title="FastCUA Live", **kw) -> None:
                self.on_stop = on_stop
                self.title = title
                self.closed = False

            def start(self) -> bool:
                return True

            def update(self, frame_jpeg=None, **kw) -> bool:
                preview_updates.append({"has_jpg": frame_jpeg is not None, **kw})
                return True

            def close(self) -> None:
                self.closed = True

        cfg = Config()
        with mock.patch("fastcua.cdp_live.CDPLiveSession", _MockCDPSess), \
             mock.patch("fastcua.preview.PreviewClient", _MockPreview):
            sess = BackgroundSession.start_from_options(cfg, task="打开浏览器搜索aws")
            self.assertIsNotNone(sess)
            self.assertEqual(sess.backend, "cdp")
            self.assertFalse(sess.headless)
            self.assertTrue(sess.hide_window)
            self.assertIsNotNone(sess.preview)
            self.assertEqual(len(started_sessions), 1)
            self.assertFalse(started_sessions[0]["headless"])
            self.assertTrue(started_sessions[0]["hide_window"])
            self.assertGreaterEqual(len(preview_updates), 1)
            sess.close()
            self.assertTrue(sess.preview is None)

            sess2 = BackgroundSession.start_from_options(cfg, task="打开浏览器搜索aws", headless=True, preview=False)
            self.assertIsNotNone(sess2)
            self.assertTrue(sess2.headless)
            self.assertFalse(sess2.hide_window)
            self.assertIsNone(sess2.preview)
            sess2.close()

            sess3 = BackgroundSession.start_from_options(cfg, task="打开浏览器搜索aws", headless=False, preview=False)
            self.assertIsNotNone(sess3)
            self.assertFalse(sess3.headless)
            self.assertFalse(sess3.hide_window)
            sess3.close()

        class _BrokenCDP:
            def __init__(self, **kw) -> None:
                pass

            def __enter__(self):
                raise RuntimeError("chrome launch failed")

            def __exit__(self, *exc):
                pass

        with mock.patch("fastcua.cdp_live.CDPLiveSession", _BrokenCDP):
            with self.assertRaises(RuntimeError) as ctx:
                BackgroundSession.start_from_options(cfg, task="打开浏览器搜索aws")
            self.assertIn("refusing to fall back to local desktop", str(ctx.exception))

    def test_agent_background_cdp_workflow_never_touches_desktop_and_streams_preview(self) -> None:
        from fastcua.agent import Agent
        from fastcua.ax import AXNode
        from fastcua.plan import Step
        from fastcua.safety import Aborted

        target_url = "https://" + ".".join(("example", "org", "search"))
        preview_updates: list[dict] = []
        fake_input = _FakeInput()
        navigated: list[str] = []

        class _MockCDPSess:
            def __init__(self, **kw) -> None:
                self.url = kw.get("url", "about:blank")
                self.port = 9444
                self.headless = kw.get("headless", True)
                self.input = fake_input
                self._closed = False
                self._rgb = (10, 20, 30)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._closed = True

            def is_alive(self) -> bool:
                return not self._closed

            def navigate(self, url: str, timeout_s: float = 10.0) -> None:
                navigated.append(url)
                self.url = url
                self._rgb = (40, 80, 120)

            def page_info(self) -> dict[str, str]:
                return {"title": "Results for aws" if "aws" in self.url else "Example Search", "url": self.url}

            def dom_ax_nodes(self) -> list[AXNode]:
                return [
                    AXNode(None, "AXSearchField", "Search", "Search", "", "q", Rect(200, 120, 400, 40), 1),
                    AXNode(None, "AXButton", "Go", "Go", "", "go", Rect(620, 120, 60, 40), 1),
                ]

            def page_text(self) -> str:
                return "aws results loaded" if ("aws" in str(fake_input.events) or "aws" in self.url) else "home page"

            def run_cdp_op(self, op: str, **kw) -> tuple[bool, str]:
                return True, f"ran {op}"

            def capture(self):
                img = np.zeros((200, 800, 3), dtype=np.uint8)
                img[:, :] = self._rgb
                fr = Frame(img, 0.0, 0.0, 1.0)
                pinfo = self.page_info()
                return fr, {
                    "backend": "cdp",
                    "app": "Chrome (CDP)",
                    "bundle": "fastcua.cdp",
                    "window_title": pinfo["title"],
                    "url": pinfo["url"],
                    "window_rect": fr.screen_rect,
                }

        class _MockPreview:
            def __init__(self, *, on_stop=None, title="FastCUA Live", **kw) -> None:
                self.on_stop = on_stop
                self.title = title

            def start(self) -> bool:
                return True

            def update(self, frame_jpeg=None, **kw) -> bool:
                preview_updates.append({"has_jpg": frame_jpeg is not None, **kw})
                return True

            def close(self) -> None:
                pass

        cfg = Config()
        cfg.pause_on_user_input = True
        cfg.failsafe_corner = True
        ag = Agent(cfg, verbose=False)

        with mock.patch("fastcua.cdp_live.CDPLiveSession", _MockCDPSess), \
             mock.patch("fastcua.preview.PreviewClient", _MockPreview), \
             mock.patch("fastcua.agent.frontmost_window", side_effect=AssertionError("desktop frontmost_window must not be called")), \
             mock.patch.object(ag.input, "click", side_effect=AssertionError("desktop click must not be called")), \
             mock.patch.object(ag.input, "type_text", side_effect=AssertionError("desktop type_text must not be called")), \
             mock.patch.object(ag.input, "hotkey", side_effect=AssertionError("desktop hotkey must not be called")):

            sess = ag.start_session(task="打开浏览器搜索aws")
            self.assertIsNotNone(sess)
            self.assertTrue(ag.in_background)

            p = ag.observe(fresh=True)
            self.assertEqual(p.info["backend"], "cdp")
            self.assertEqual(len(p.ax_nodes()), 2)

            r_goto = ag.execute(Step("goto", url=target_url, expect={"type": "none"}))
            self.assertTrue(r_goto.ok)
            self.assertEqual(navigated[-1], target_url)

            r_type = ag.execute(Step("type", label="Search", text="aws", expect={"type": "none"}))
            self.assertTrue(r_type.ok)

            r_ret = ag.execute(Step("hotkey", keys=["return"], expect={"type": "text_appears", "value": "aws", "timeout_s": 1.0}))
            self.assertTrue(r_ret.ok)

            r_click = ag.execute(Step("click", label="Go", expect={"type": "none"}))
            self.assertTrue(r_click.ok)

            r_scroll = ag.execute(Step("scroll", scroll=-3, expect={"type": "none"}))
            self.assertTrue(r_scroll.ok)

            r_wait = ag.execute(Step("wait_for", label="aws", text="1.0"))
            self.assertTrue(r_wait.ok)

            target_url2 = target_url + "?q=aws"
            r_open = ag.execute(Step("open_app", text="Google Chrome", url=target_url2, expect={"type": "none"}))
            self.assertTrue(r_open.ok)
            self.assertEqual(navigated[-1], target_url2)

            r_cdp = ag.execute(Step("cdp", text='{"op":"text"}'))
            self.assertTrue(r_cdp.ok)
            self.assertIn("ran text", r_cdp.msg)

            # Safety flags must be restored after background steps
            self.assertTrue(ag.safety.pause_on_user_input)
            self.assertTrue(ag.safety.failsafe_corner)

            # Preview HUD received cursor + click + post-step updates
            clicked_updates = [u for u in preview_updates if u.get("click") and u.get("cursor") is not None]
            self.assertGreaterEqual(len(clicked_updates), 2)
            self.assertTrue(any(ev[0] == "click" for ev in fake_input.events))
            self.assertTrue(any(ev[0] == "scroll" for ev in fake_input.events))
            self.assertTrue(any(ev[0] == "type_text" and ev[1] == "aws" for ev in fake_input.events))
            self.assertTrue(any(ev[0] == "hotkey" and ev[1] == ("return",) for ev in fake_input.events))

            # desktop_override temporarily isolates desktop mode without closing background session
            with ag.desktop_override():
                self.assertFalse(ag.in_background)
            self.assertTrue(ag.in_background)

            # Clicking Stop in PiP HUD aborts cleanly
            sess._handle_stop()
            with self.assertRaises(Aborted):
                ag.execute(Step("hotkey", keys=["return"]))
            self.assertFalse(ag.in_background)

    def test_cli_and_mcp_session_dispatch(self) -> None:
        from fastcua import cli, mcp_server
        from fastcua.agent import Agent

        p = cli._build_parser()
        a_sess = p.parse_args(["session", "start", "--task", "打开浏览器搜索aws", "--no-headless", "--no-preview"])
        self.assertEqual(a_sess.cmd, "session")
        self.assertEqual(a_sess.action, "start")
        self.assertIs(a_sess.headless, False)
        self.assertIs(a_sess.preview, False)

        # Default observe/act retain None for --headless / --preview / --backend
        a_obs_plain = p.parse_args(["observe"])
        self.assertIsNone(a_obs_plain.backend)
        self.assertIsNone(a_obs_plain.headless)
        self.assertIsNone(a_obs_plain.preview)

        a_act_close = p.parse_args(["act", '[{"action":"hotkey","keys":["return"]}]', "--backend", "cdp", "--close-session"])
        self.assertEqual(a_act_close.backend, "cdp")
        self.assertTrue(a_act_close.close_session)

        # --no-daemon with session must return non-zero with clear error
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = cli.main(["--no-daemon", "session", "start", "--task", "test"])
        self.assertEqual(rc, 1)
        self.assertIn("requires the background daemon", buf.getvalue())

        class _StubSess:
            def __init__(self, **kw) -> None:
                self.url = kw.get("url", "about:blank")
                self.port = 9555
                self.headless = kw.get("headless", True)
                self.input = _FakeInput()
                self._closed = False

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._closed = True

            def is_alive(self) -> bool:
                return not self._closed

            def dom_ax_nodes(self):
                return []

            def page_text(self) -> str:
                return "stub"

            def capture(self):
                fr = Frame(np.zeros((100, 200, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
                return fr, {"backend": "cdp", "app": "Chrome (CDP)", "bundle": "fastcua.cdp", "window_title": "Stub", "url": self.url, "window_rect": fr.screen_rect}

        class _StubPreview:
            def __init__(self, **kw) -> None:
                pass

            def start(self) -> bool:
                return True

            def update(self, *a, **kw) -> bool:
                return True

            def close(self) -> None:
                pass

        cfg = Config()
        ag = Agent(cfg, verbose=False)
        with mock.patch("fastcua.cdp_live.CDPLiveSession", _StubSess), \
             mock.patch("fastcua.preview.PreviewClient", _StubPreview):
            buf_obs = io.StringIO()
            with mock.patch("sys.stdout", buf_obs):
                rc_obs = cli.dispatch(["observe", "--backend", "cdp", "--url", "https://example.org", "--no-shot"], cfg, agent=ag)
            self.assertEqual(rc_obs, 0)
            self.assertIn("Chrome (CDP)", buf_obs.getvalue())
            self.assertTrue(ag.in_background)

            buf_act = io.StringIO()
            with mock.patch("sys.stdout", buf_act):
                rc_act = cli.dispatch(
                    ["act", '[{"action":"hotkey","keys":["return"],"expect":{"type":"none"}}]', "--backend", "cdp", "--no-observe", "--close-session"],
                    cfg,
                    agent=ag,
                )
            self.assertEqual(rc_act, 0)
            self.assertFalse(ag.in_background)

            r_start = mcp_server.handle_request(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "fastcua_session", "arguments": {"action": "start", "task": "打开浏览器搜索aws"}}},
                ag, cfg,
            )
            txt = r_start["result"]["content"][0]["text"]
            self.assertFalse(r_start["result"]["isError"])
            self.assertIn('"backend": "cdp"', txt)
            self.assertTrue(ag.in_background)

            r_status = mcp_server.handle_request(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "fastcua_session", "arguments": {"action": "status"}}},
                ag, cfg,
            )
            self.assertIn('"alive": true', r_status["result"]["content"][0]["text"])

            r_stop = mcp_server.handle_request(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "fastcua_session", "arguments": {"action": "stop"}}},
                ag, cfg,
            )
            self.assertIn("session stopped", r_stop["result"]["content"][0]["text"])
            self.assertFalse(ag.in_background)


class TestTakeoverPauseResumeAndReplan(unittest.TestCase):
    def test_preview_client_takeover_resume_events_and_set_paused(self) -> None:
        events: list[str] = []
        written = io.BytesIO()
        stdout_buf = io.BytesIO(b"TAKEOVER\nRESUME\n")

        fake_proc = types.SimpleNamespace(
            stdin=written,
            stdout=stdout_buf,
            wait=lambda timeout=None: 0,
            terminate=lambda: None,
        )
        cli = PreviewClient(
            on_stop=lambda: events.append("STOP"),
            on_takeover=lambda: events.append("TAKEOVER"),
            on_resume=lambda: events.append("RESUME"),
            proc_factory=lambda cmd: fake_proc,
        )
        self.assertTrue(cli.start())
        cli._reader_thread.join(timeout=2.0)
        cli._controls.join(timeout=2.0)
        self.assertEqual(events, ["TAKEOVER", "RESUME"])

        self.assertTrue(cli.set_paused(True))
        self.assertTrue(cli.set_paused(False))
        lines = [json.loads(ln) for ln in written.getvalue().decode().splitlines() if ln.strip()]
        self.assertEqual(lines[0], {"cmd": "state", "paused": True})
        self.assertEqual(lines[1], {"cmd": "state", "paused": False})
        cli.close()

    def test_cdp_reveal_for_user_and_hide_for_background(self) -> None:
        hidden_calls: list[tuple[int, bool]] = []
        activated: list[int] = []
        cdp_calls: list[tuple[str, dict]] = []

        class _FakeCDP2:
            def call(self, method: str, params: dict | None = None) -> dict:
                cdp_calls.append((method, params or {}))
                if method == "Browser.getWindowForTarget":
                    return {"windowId": 42, "bounds": {"left": -32000, "top": -32000, "width": 1280, "height": 800, "windowState": "minimized"}}
                return {}

            def close(self) -> None:
                pass

        sess = CDPLiveSession(cdp_client=_FakeCDP2(), hide_window=True, show_cursor=True)
        sess._browser_pid = 8888
        with mock.patch("fastcua.cdp_live._frontmost_app_pid", return_value=7777), \
             mock.patch("fastcua.cdp_live._set_pid_hidden", side_effect=lambda pid, h: hidden_calls.append((pid, h)) or True), \
             mock.patch("fastcua.cdp_live._activate_pid", side_effect=lambda pid: activated.append(pid) or True):
            self.assertTrue(sess.reveal_for_user())
            self.assertIn((8888, False), hidden_calls)
            self.assertIn(8888, activated)
            self.assertTrue(any(m == "Page.bringToFront" for m, _ in cdp_calls))
            self.assertTrue(any(m == "Browser.setWindowBounds" for m, _ in cdp_calls))
            self.assertTrue(any(
                m == "Runtime.evaluate" and "__fastcua_set_cursor_visible(false)" in p.get("expression", "")
                for m, p in cdp_calls
            ))

            self.assertTrue(sess.hide_for_background())
            self.assertIn((8888, True), hidden_calls)
            self.assertIn(7777, activated)
            self.assertTrue(any(
                m == "Runtime.evaluate" and "__fastcua_set_cursor_visible(true)" in p.get("expression", "")
                for m, p in cdp_calls
            ))

    def test_mid_batch_takeover_pauses_reveals_skips_stale_steps_and_replans(self) -> None:
        from fastcua import cli, mcp_server
        from fastcua.agent import Agent
        from fastcua.ax import AXNode

        lifecycle: list[str] = []
        fake_input = _FakeInput()

        class _MockCDP3:
            def __init__(self, **kw) -> None:
                self.url = kw.get("url", "about:blank")
                self.port = 9666
                self.headless = kw.get("headless", False)
                self.hide_window = kw.get("hide_window", True)
                self.input = fake_input
                self._closed = False
                self._user_page = False

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._closed = True

            def is_alive(self) -> bool:
                return not self._closed

            def reveal_for_user(self) -> bool:
                lifecycle.append("reveal")
                self._user_page = True
                return True

            def hide_for_background(self) -> bool:
                lifecycle.append("hide")
                return True

            def page_info(self) -> dict[str, str]:
                return {"title": "User Checked Out" if self._user_page else "Initial Page", "url": self.url}

            def dom_ax_nodes(self) -> list[AXNode]:
                if self._user_page:
                    return [AXNode(None, "AXButton", "Finish", "Finish", "", "fin", Rect(250, 120, 100, 40), 1)]
                return [
                    AXNode(None, "AXButton", "Step1", "Step1", "", "s1", Rect(100, 100, 80, 40), 1),
                    AXNode(None, "AXButton", "StaleStep2", "StaleStep2", "", "s2", Rect(200, 100, 80, 40), 1),
                ]

            def page_text(self) -> str:
                return "User Checked Out" if self._user_page else "Initial Page"

            def capture(self):
                fr = Frame(np.zeros((200, 400, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
                pinfo = self.page_info()
                return fr, {"backend": "cdp", "app": "Chrome (CDP)", "bundle": "fastcua.cdp", "window_title": pinfo["title"], "url": self.url, "window_rect": fr.screen_rect}

        paused_states: list[bool] = []

        class _MockPrev3:
            def __init__(self, *, on_stop=None, on_takeover=None, on_resume=None, **kw) -> None:
                self.on_takeover = on_takeover
                self.on_resume = on_resume

            def start(self) -> bool:
                return True

            def set_paused(self, paused: bool) -> bool:
                paused_states.append(paused)
                return True

            def update(self, *a, **kw) -> bool:
                return True

            def close(self) -> None:
                pass

        cfg = Config()
        ag = Agent(cfg, verbose=False)

        with mock.patch("fastcua.cdp_live.CDPLiveSession", _MockCDP3), \
             mock.patch("fastcua.preview.PreviewClient", _MockPrev3):
            sess = ag.start_session(task="打开浏览器搜索aws")
            self.assertIsNotNone(sess)
            self.assertFalse(sess.headless)
            self.assertTrue(sess.hide_window)

            # Intercept first step click -> user triggers takeover mid-batch, then resumes after 60ms!
            orig_click = fake_input.click

            def _click_and_trigger_takeover(x, y, button="left", count=1):
                orig_click(x, y, button, count)
                sess.takeover()
                threading.Timer(0.06, sess.resume).start()

            fake_input.click = _click_and_trigger_takeover

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.dispatch(
                    ["act", '[{"action":"click","label":"Step1","expect":{"type":"none"}},{"action":"click","label":"StaleStep2","expect":{"type":"none"}}]', "--no-shot"],
                    cfg,
                    agent=ag,
                )
            out = buf.getvalue()
            self.assertEqual(rc, 3)
            self.assertIn("[USER_TAKEOVER_RESUMED]", out)
            self.assertIn("Finish", out)  # Fresh post-user observation printed!
            # StaleStep2 must NOT have been clicked (only 1 click occurred)!
            clicks = [ev for ev in fake_input.events if ev[0] == "click"]
            self.assertEqual(len(clicks), 1)
            self.assertEqual(lifecycle, ["reveal", "hide"])
            self.assertEqual(paused_states, [True, False])

            # Next freshly planned step executes normally on the new post-user element!
            fake_input.click = orig_click
            res_fin = mcp_server.handle_request(
                {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "fastcua_act", "arguments": {"steps": [{"action": "click", "label": "Finish", "expect": {"type": "none"}}]}}},
                ag, cfg,
            )
            self.assertFalse(res_fin["result"]["isError"])
            self.assertEqual(len([ev for ev in fake_input.events if ev[0] == "click"]), 2)
            ag.close_session()

    def test_realtime_engine_pauses_on_takeover_and_replans_on_resume(self) -> None:
        from fastcua.agent import _LiveTakeoverGate

        inp = _FakeInput()
        safety = Safety(failsafe_corner=False, pause_on_user_input=False, confirm_dangerous=False)
        captured_prompts: list[str] = []
        turn_idx = {"n": 0}
        user_edited = {"done": False}
        lifecycle: list[str] = []

        class _FakeBackendCtx:
            def reveal_for_user(self):
                lifecycle.append("reveal")
                user_edited["done"] = True
                return True

            def hide_for_background(self):
                lifecycle.append("hide")
                return True

        def _cap():
            rgb = (20, 180, 20) if user_edited["done"] else (20, 20, 180)
            img = np.zeros((160, 240, 3), dtype=np.uint8)
            img[:, :] = rgb
            return Frame(img, 0.0, 0.0, 1.0), {"backend": "cdp"}

        gate = _LiveTakeoverGate(_FakeBackendCtx(), _cap, safety, backend_name="cdp")

        def _stream(msgs):
            turn_idx["n"] += 1
            text_parts = [c["text"] for c in msgs[-1]["content"] if isinstance(c, dict) and c.get("type") == "text"]
            captured_prompts.append(text_parts[-1] if text_parts else "")
            if turn_idx["n"] == 1:
                # Emit first action, then pause for takeover BEFORE second stale action!
                yield "«click!100,100»"
                gate.takeover()
                threading.Timer(0.06, gate.resume).start()
                yield "«click!900,900»"
            else:
                yield '«done!"replanned after user"»'

        eng = RealtimeEngine(
            Config(),
            inp=inp,
            safety=safety,
            stream_fn=_stream,
            capture_fn=_cap,
            backend_name="cdp",
            background_mode=True,
            takeover_gate=gate,
            verbose=False,
        )
        res = eng.run("test takeover", max_turns=4)
        self.assertTrue(res.ok)
        self.assertEqual(res.turns, 2)
        self.assertEqual(res.summary, "replanned after user")
        self.assertEqual(lifecycle, ["reveal", "hide"])
        # Stale second click (900,900) must NOT have executed!
        clicks = [ev for ev in inp.events if ev[0] == "click"]
        self.assertEqual(len(clicks), 1)
        self.assertIn("user_takeover=yes", captured_prompts[1])
        self.assertIn("USER_TAKEOVER", captured_prompts[1])

    def test_wait_for_resume_event_and_cli_wait_resume(self) -> None:
        from fastcua import cli
        from fastcua.agent import Agent
        from fastcua.ax import AXNode

        fake_input = _FakeInput()

        class _MockCDP4:
            def __init__(self, **kw) -> None:
                self.url = kw.get("url", "about:blank")
                self.port = 9777
                self.headless = kw.get("headless", False)
                self.hide_window = kw.get("hide_window", True)
                self.input = fake_input
                self._closed = False
                self._edited = False

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._closed = True

            def is_alive(self) -> bool:
                return not self._closed

            def reveal_for_user(self) -> bool:
                self._edited = True
                return True

            def hide_for_background(self) -> bool:
                return True

            def page_info(self) -> dict[str, str]:
                return {"title": "Post User Edit" if self._edited else "Before", "url": self.url}

            def dom_ax_nodes(self) -> list[AXNode]:
                if self._edited:
                    return [AXNode(None, "AXButton", "SubmitOrder", "SubmitOrder", "", "sub", Rect(100, 80, 120, 40), 1)]
                return []

            def page_text(self) -> str:
                return "Post User Edit" if self._edited else "Before"

            def capture(self):
                fr = Frame(np.zeros((200, 400, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
                pinfo = self.page_info()
                return fr, {"backend": "cdp", "app": "Chrome (CDP)", "bundle": "fastcua.cdp", "window_title": pinfo["title"], "url": self.url, "window_rect": fr.screen_rect}

        class _MockPrev4:
            def __init__(self, **kw) -> None:
                pass

            def start(self) -> bool:
                return True

            def set_paused(self, paused: bool) -> bool:
                return True

            def update(self, *a, **kw) -> bool:
                return True

            def close(self) -> None:
                pass

        cfg = Config()
        ag = Agent(cfg, verbose=False)

        with mock.patch("fastcua.cdp_live.CDPLiveSession", _MockCDP4), \
             mock.patch("fastcua.preview.PreviewClient", _MockPrev4):
            sess = ag.start_session(task="打开浏览器")
            self.assertIsNotNone(sess)
            self.assertEqual(sess.resume_seq, 0)

            # 1. Blocks until takeover -> resume completes and returns "resumed"
            res_holder: list[str] = []
            t = threading.Thread(target=lambda: res_holder.append(sess.wait_for_resume_event(timeout_s=2.0)), daemon=True)
            t.start()
            time.sleep(0.05)
            sess.takeover()
            time.sleep(0.05)
            sess.resume()
            t.join(timeout=2.0)
            self.assertEqual(res_holder, ["resumed"])
            self.assertEqual(sess.resume_seq, 1)

            # 2. Pre-existing user_intervened=True returns "resumed" immediately (even before clearing)
            self.assertEqual(sess.wait_for_resume_event(timeout_s=0.2), "resumed")
            self.assertTrue(sess.consume_user_intervened())

            # 3. Second wait_for_resume_event() cleanly replaces older waiter with "replaced"
            old_holder: list[str] = []
            t_old = threading.Thread(target=lambda: old_holder.append(sess.wait_for_resume_event(timeout_s=2.0)), daemon=True)
            t_old.start()
            time.sleep(0.05)
            new_holder: list[str] = []
            t_new = threading.Thread(target=lambda: new_holder.append(sess.wait_for_resume_event(timeout_s=2.0)), daemon=True)
            t_new.start()
            t_old.join(timeout=2.0)
            self.assertEqual(old_holder, ["replaced"])

            # 5. CLI dispatch session wait-resume wakes on resume and outputs fresh observation
            threading.Timer(0.05, lambda: (sess.takeover(), sess.resume())).start()
            t_new.join(timeout=2.0)
            self.assertEqual(new_holder, ["resumed"])

            # Also test CLI dispatch directly
            sess.takeover()
            threading.Timer(0.05, sess.resume).start()
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.dispatch(["session", "wait-resume", "--no-shot"], cfg, agent=ag)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("[USER_TAKEOVER_RESUMED]", out)
            self.assertIn("SubmitOrder", out)
            self.assertFalse(sess.user_intervened)

            # 4. close() / _handle_stop() wakes active waiter immediately with "stopped"
            stop_holder: list[str] = []
            t_stop = threading.Thread(target=lambda: stop_holder.append(sess.wait_for_resume_event(timeout_s=2.0)), daemon=True)
            t_stop.start()
            time.sleep(0.05)
            sess._handle_stop()
            t_stop.join(timeout=2.0)
            self.assertEqual(stop_holder, ["stopped"])
            ag.close_session()

    def test_simple_ws_reassembles_fragmented_frames_with_interleaved_ping(self) -> None:
        import socket as _sock
        import struct as _struct
        from fastcua.cdp import _SimpleWS

        def _make_server_frame(fin: int, opcode: int, payload: bytes) -> bytes:
            b1 = ((0x80 if fin else 0x00) | (opcode & 0x0F))
            n = len(payload)
            hdr = bytearray([b1])
            if n < 126:
                hdr.append(n)
            elif n < 65536:
                hdr.append(126)
                hdr.extend(_struct.pack("!H", n))
            else:
                hdr.append(127)
                hdr.extend(_struct.pack("!Q", n))
            return bytes(hdr) + payload

        srv, cli = _sock.socketpair()
        try:
            ws = _SimpleWS.__new__(_SimpleWS)
            ws.sock = cli
            ws._extra = b""

            msg1_part1 = b'{"id":1,'
            msg1_part2 = b'"result":{"ok":true}}'
            srv.sendall(_make_server_frame(0, 0x1, msg1_part1))
            srv.sendall(_make_server_frame(1, 0x9, b"hi"))
            srv.sendall(_make_server_frame(1, 0x0, msg1_part2))

            got1 = ws.recv_text()
            self.assertEqual(got1, '{"id":1,"result":{"ok":true}}')

            # Verify client sent masked 0x8A pong frame for b"hi"
            srv.settimeout(1.0)
            pong = srv.recv(64)
            self.assertEqual(pong[0], 0x8A)
            self.assertEqual(pong[1] & 0x7F, 2)
            self.assertTrue(bool(pong[1] & 0x80))
            mask = pong[2:6]
            decoded_pong = bytes(pong[6 + i] ^ mask[i & 3] for i in range(2))
            self.assertEqual(decoded_pong, b"hi")

            # Also test >125-byte extended frame split across continuation frames
            big_text = '{"big":"' + ("X" * 300) + '"}'
            big_b = big_text.encode("utf-8")
            srv.sendall(_make_server_frame(0, 0x1, big_b[:150]))
            srv.sendall(_make_server_frame(1, 0x0, big_b[150:]))
            self.assertEqual(ws.recv_text(), big_text)
        finally:
            try:
                srv.close()
            except Exception:
                pass
            try:
                cli.close()
            except Exception:
                pass

    def test_cdp_active_tab_sync_reconnect_and_visible_window_preview(self) -> None:
        from fastcua.bg_macos import WindowInfo

        ws1 = "ws://127.0.0.1:9444/devtools/page/TAB1"
        ws2 = "ws://127.0.0.1:9444/devtools/page/TAB2"
        ws_user = "ws://127.0.0.1:9444/devtools/page/USER_OTHER"
        ws_ded = "ws://127.0.0.1:9444/devtools/page/DED1"

        clients_by_ws: dict[str, list] = {}

        class _TabCDP(_FakeCDP):
            def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                rgb = (240, 20, 20) if ws_url == ws1 else (20, 220, 20)
                super().__init__(rgb=rgb)
                self.ws_url = ws_url
                self.fail_next_cap = False
                clients_by_ws.setdefault(ws_url, []).append(self)

            def call(self, method: str, params: dict | None = None) -> dict:
                if method == "Page.captureScreenshot" and self.fail_next_cap:
                    self.fail_next_cap = False
                    raise BrokenPipeError(32, "Broken pipe")
                if method == "Runtime.evaluate" and "JSON.stringify" in (params or {}).get("expression", ""):
                    u = "https://tab1.local/" if self.ws_url == ws1 else "https://tab2.local/"
                    t = "Tab1" if self.ws_url == ws1 else "Tab2"
                    return {"result": {"value": json.dumps({"title": t, "url": u})}}
                return super().call(method, params)

        c1 = _TabCDP(ws1)
        sess = CDPLiveSession(cdp_client=c1, port=9444, headless=False, hide_window=True, show_cursor=True)
        sess._owns_browser = True
        sess._browser_pid = 9999
        sess._cursor_hidden_for_user = True
        sess.start()

        # 1. Switching active tab in owned browser migrates _cdp and _input._cdp + preserves hidden cursor
        tabs_tab2_first = [
            {"id": "DEV", "url": "devtools://devtools/bundled/inspector.html", "webSocketDebuggerUrl": "ws://127.0.0.1:9444/devtools/page/DEV"},
            {"id": "TAB2", "url": "https://tab2.local/", "webSocketDebuggerUrl": ws2},
            {"id": "TAB1", "url": "https://tab1.local/", "webSocketDebuggerUrl": ws1},
        ]
        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9444, tabs_tab2_first)), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _TabCDP):
            fr2, info2 = sess.capture()
            self.assertEqual(info2["url"], "https://tab2.local/")
            self.assertGreater(fr2.image.mean(axis=(0, 1))[1], 180)
            self.assertEqual(sess._cdp.ws_url, ws2)
            self.assertIs(sess._input._cdp, sess._cdp)
            self.assertTrue(c1.closed)
            self.assertTrue(any(
                m == "Runtime.evaluate" and "__fastcua_set_cursor_visible(false)" in p.get("expression", "")
                for m, p in sess._cdp.calls
            ))

            # 2. BrokenPipeError triggers force_reconnect and retries capture cleanly
            old_c2 = sess._cdp
            old_c2.fail_next_cap = True
            fr_rec, info_rec = sess.capture()
            self.assertEqual(info_rec["url"], "https://tab2.local/")
            self.assertIsNot(sess._cdp, old_c2)
            self.assertTrue(old_c2.closed)
            self.assertGreater(fr_rec.image.mean(axis=(0, 1))[1], 180)

        # An unrelated frontmost window must never appear in the bound tab's preview.
        with mock.patch.object(sess, "_capture_visible_window") as window, \
             mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9444, tabs_tab2_first)):
            _, info_fb = sess.capture_for_preview()
            window.assert_not_called()
            self.assertEqual(info_fb["url"], "https://tab2.local/")

        # 4. External attached browser (_owns_browser=False) MUST NOT follow other user tabs
        c_ded = _TabCDP(ws_ded)
        ext = CDPLiveSession(cdp_client=c_ded, port=9444, show_cursor=False)
        ext._owns_browser = False
        ext._created_target_id = "DED1"
        ext._active_ws_url = ws_ded
        ext_tabs = [
            {"id": "USER_OTHER", "url": "https://user.secret/", "webSocketDebuggerUrl": ws_user},
            {"id": "DED1", "url": "https://agent.tab/", "webSocketDebuggerUrl": ws_ded},
        ]
        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9444, ext_tabs)), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _TabCDP):
            self.assertFalse(ext.sync_active_target())
            self.assertIs(ext._cdp, c_ded)

        sess.close()
        ext.close()

    def test_paused_mirror_loop_updates_live_and_resume_does_not_block_on_slow_capture(self) -> None:
        from fastcua.session import BackgroundSession

        cap_gate = threading.Event()
        slow_entered = threading.Event()
        call_n = {"n": 0}
        prev_updates: list[tuple[bytes, str, object]] = []
        paused_cmds: list[bool] = []
        lifecycle: list[str] = []

        class _SlowCapBackend:
            def __init__(self) -> None:
                self.input = _FakeInput()
                self.port = 9555

            def reveal_for_user(self) -> bool:
                lifecycle.append("reveal")
                return True

            def hide_for_background(self) -> bool:
                lifecycle.append("hide")
                return True

            def capture_for_preview(self):
                call_n["n"] += 1
                n = call_n["n"]
                if n == 3:
                    slow_entered.set()
                    cap_gate.wait(timeout=1.5)
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                img[:, :] = (min(250, n * 60), 40, max(10, 240 - n * 50))
                fr = Frame(img, 0.0, 0.0, 1.0)
                return fr, {"backend": "cdp", "url": f"https://step{n}.local/", "mirror_source": "window"}

            def capture(self):
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                img[:, :] = (10, 200, 10)
                return Frame(img, 0.0, 0.0, 1.0), {"backend": "cdp", "url": "https://resumed.local/", "window_title": "Resumed"}

            def is_alive(self) -> bool:
                return True

            def close(self) -> None:
                cap_gate.set()

        class _RecPrev:
            def start(self) -> bool:
                return True

            def set_paused(self, paused: bool) -> bool:
                paused_cmds.append(paused)
                return True

            def update(self, jpg, *, paused=None, status="", **kw) -> bool:
                prev_updates.append((jpg or b"", status, paused))
                return True

            def close(self) -> None:
                pass

        sess = BackgroundSession(backend="cdp", backend_obj=_SlowCapBackend(), cfg=Config(), preview=_RecPrev())
        try:
            self.assertTrue(sess.takeover())
            self.assertTrue(slow_entered.wait(timeout=2.0))
            # Even while mirror capture #3 is blocked on cap_gate, resume() completes promptly without deadlock!
            t0 = time.monotonic()
            self.assertTrue(sess.resume())
            dt = time.monotonic() - t0
            self.assertLess(dt, 0.5)
            cap_gate.set()

            takeover_jpgs = [jpg for jpg, st, _ in prev_updates if st == "user takeover"]
            self.assertGreaterEqual(len(takeover_jpgs), 2)
            self.assertNotEqual(takeover_jpgs[0], takeover_jpgs[1])
            self.assertTrue(all(p is None for _, _, p in prev_updates))
            self.assertEqual(paused_cmds, [True, False])
            self.assertEqual(lifecycle, ["reveal", "hide"])
            self.assertEqual(sess.resume_seq, 1)
            self.assertEqual(sess.url, "https://resumed.local/")
        finally:
            cap_gate.set()
            sess.close()


class TestSingletonBrowserAndTabDedupe(unittest.TestCase):
    def test_normalize_page_url_and_tab_deduplication_on_navigate(self) -> None:
        from fastcua import cdp as cdp_mod
        from fastcua.cdp_live import normalize_page_url

        self.assertNotEqual(
            normalize_page_url("https://demo.playwright.dev/todomvc/#/"),
            normalize_page_url("https://demo.playwright.dev/todomvc/"),
        )
        self.assertEqual(
            normalize_page_url("https://Example.COM:443"),
            normalize_page_url("https://example.com/"),
        )
        self.assertNotEqual(
            normalize_page_url("https://demo.playwright.dev/todomvc/#/active"),
            normalize_page_url("https://demo.playwright.dev/todomvc/#/completed"),
        )
        self.assertNotEqual(
            normalize_page_url("https://www.bing.com/search?q=aws"),
            normalize_page_url("https://www.bing.com/search?q=gcp"),
        )

        ws1 = "ws://127.0.0.1:9511/devtools/page/T1"
        ws2 = "ws://127.0.0.1:9511/devtools/page/T2"
        nav_calls: list[str] = []
        activated: list[str] = []

        class _DedupCDP(_FakeCDP):
            def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                super().__init__()
                self.ws_url = ws_url

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def call(self, method: str, params: dict | None = None) -> dict:
                if method == "Page.navigate":
                    nav_calls.append(str((params or {}).get("url") or ""))
                return super().call(method, params)

        c1 = _DedupCDP(ws1)
        sess = CDPLiveSession(cdp_client=c1, port=9511, show_cursor=False)
        sess._owns_browser = True
        sess._active_ws_url = ws1
        sess.start()

        tabs = [
            {"id": "T1", "url": "https://demo.playwright.dev/todomvc/#/", "webSocketDebuggerUrl": ws1},
            {"id": "T2", "url": "https://example.com/", "webSocketDebuggerUrl": ws2},
        ]

        class _OkResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                pass
            def read(self):
                return b"Target activated"

        def _fake_urlopen(u, timeout=1.0):
            s = str(u)
            if "/json/activate/" in s:
                activated.append(s.rsplit("/", 1)[-1])
                return _OkResp()
            raise AssertionError(f"unexpected URL {s}")

        with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9511, tabs)), \
             mock.patch("fastcua.cdp_live._PersistentCDP", _DedupCDP), \
             mock.patch("fastcua.cdp_live.urllib.request.urlopen", side_effect=_fake_urlopen):
            # 1. Navigating to canonical equivalent of current tab T1 skips Page.navigate
            sess.navigate("https://demo.playwright.dev/todomvc/#/")
            self.assertEqual(nav_calls, [])
            self.assertEqual(sess._cdp.ws_url, ws1)

            # 2. Navigating to https://example.com activates & switches to existing T2 without Page.navigate
            sess.navigate("https://example.com")
            self.assertEqual(nav_calls, [])
            self.assertEqual(activated, ["T2"])
            self.assertEqual(sess._cdp.ws_url, ws2)

            # 2b. Even if Chrome switched active front tab away behind _active_ws_url's back, navigate reactivates T1
            sess._cdp = _DedupCDP(ws1)
            sess._active_ws_url = ws1
            with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9511, [tabs[1], tabs[0]])):
                sess.navigate("https://demo.playwright.dev/todomvc/#/")
                self.assertEqual(activated, ["T2", "T1"])
                self.assertEqual(sess._cdp.ws_url, ws1)

        # 3. Direct run_cdp(op="navigate") also reuses an existing matching tab
        with mock.patch("fastcua.cdp.discover_tabs", return_value=(9511, tabs)), \
             mock.patch("fastcua.cdp.CDPClient", _DedupCDP), \
             mock.patch("fastcua.cdp.urllib.request.urlopen", side_effect=_fake_urlopen):
            ok_nav, msg_nav = cdp_mod.run_cdp("navigate", url="https://example.com", port=9511)
            self.assertTrue(ok_nav)
            self.assertIn("reused existing tab", msg_nav)

        sess.close()

    def test_managed_browser_singleton_reuses_window_and_tabs_across_sessions(self) -> None:
        import tempfile
        from fastcua.agent import Agent
        from fastcua.cdp_live import managed_browser_state_path, managed_chrome_profile_dir

        with tempfile.TemporaryDirectory() as tmpd:
            home = Path(tmpd)
            launched: list[tuple[int, bool, str]] = []
            terminated: list[int] = []
            new_tab_reqs: list[str] = []
            nav_urls: list[str] = []
            pids = {"next": 50000}
            alive_pids: set[int] = set()

            class _Proc:
                def __init__(self, pid: int) -> None:
                    self.pid = pid
                    self.returncode = None

                def poll(self):
                    return None if self.pid in alive_pids else 0

                def terminate(self):
                    alive_pids.discard(self.pid)
                    terminated.append(self.pid)
                    self.returncode = 0

                def wait(self, timeout=None):
                    return 0

            def _fake_popen(cmd, **kw):
                pids["next"] += 1
                pid = pids["next"]
                alive_pids.add(pid)
                ud = next((c.split("=", 1)[1] for c in cmd if c.startswith("--user-data-dir=")), "")
                self.assertEqual(cmd.count("--use-mock-keychain"), int(sys.platform == "darwin"))
                self.assertEqual(cmd[-1], "about:blank")
                launched.append((pid, "--headless=new" in cmd, ud))
                return _Proc(pid)

            class _SingleCDP(_FakeCDP):
                def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
                    super().__init__()
                    self.ws_url = ws_url
                    self.loader = 0

                def call(self, method: str, params: dict | None = None) -> dict:
                    if method == "Page.getFrameTree":
                        return {"frameTree": {"frame": {"loaderId": f"L{self.loader}"}}}
                    if method in ("Page.navigate", "Page.reload"):
                        self.loader += 1
                    if method == "Page.navigate":
                        target_u = str((params or {}).get("url") or "")
                        nav_urls.append(target_u)
                        tabs_state[0]["url"] = target_u
                    if method == "Runtime.evaluate" and "document.readyState" in (params or {}).get("expression", ""):
                        return {"result": {"value": json.dumps({"rs": "complete", "href": tabs_state[0]["url"]})}}
                    return super().call(method, params)

            tabs_state = [
                {"id": "TAB_MAIN", "url": "about:blank", "webSocketDebuggerUrl": "ws://127.0.0.1:9611/devtools/page/TAB_MAIN"}
            ]

            def _fake_urlopen(req, timeout=1.0):
                u = req.full_url if hasattr(req, "full_url") else str(req)
                if "/json/new" in u:
                    new_tab_reqs.append(u)
                    raise AssertionError("singleton reuse should not create duplicate /json/new tabs")
                class _R:
                    def __enter__(self): return self
                    def __exit__(self, *a): pass
                    def read(self): return b"ok"
                return _R()

            with mock.patch("fastcua.cdp_live.find_chromium_binary", return_value="/fake/chrome"), \
                 mock.patch("fastcua.cdp_live.pick_free_port", return_value=9611), \
                 mock.patch("fastcua.cdp_live.subprocess.Popen", side_effect=_fake_popen), \
                 mock.patch("fastcua.cdp_live.discover_tabs", side_effect=lambda port=None, timeout_s=0.6: (9611, list(tabs_state))), \
                 mock.patch("fastcua.cdp_live._cdp_port_alive", side_effect=lambda port, timeout_s=0.6: bool(alive_pids)), \
                 mock.patch("fastcua.cdp_live._pid_is_alive", side_effect=lambda pid: bool(pid in alive_pids)), \
                 mock.patch("fastcua.cdp_live._terminate_pid_gracefully", side_effect=lambda pid, timeout_s=2.5: (alive_pids.discard(pid), terminated.append(pid))), \
                 mock.patch("fastcua.cdp_live._set_pid_hidden", return_value=True), \
                 mock.patch("fastcua.cdp_live._PersistentCDP", _SingleCDP), \
                 mock.patch("fastcua.cdp_live.urllib.request.urlopen", side_effect=_fake_urlopen):
                # 1. First session spawns 1 Chrome using persistent profile dir
                s1 = CDPLiveSession(
                    url="https://demo.playwright.dev/todomvc/",
                    headless=False,
                    hide_window=True,
                    show_cursor=False,
                    reuse_managed_browser=True,
                    managed_home=home,
                ).start()
                self.assertEqual(len(launched), 1)
                self.assertEqual(launched[0][2], str(managed_chrome_profile_dir(home)))
                if sys.platform == "darwin":
                    self.assertNotEqual(launched[0][2], str(home / "chrome-profile"))
                self.assertTrue(managed_browser_state_path(home).exists())
                self.assertEqual(nav_urls, ["https://demo.playwright.dev/todomvc/"])

                # 2. New session attaches to SAME Chrome PID/port + reuses existing matching tab without /json/new or navigate
                s2 = CDPLiveSession(
                    url="https://demo.playwright.dev/todomvc/",
                    headless=False,
                    hide_window=True,
                    show_cursor=False,
                    reuse_managed_browser=True,
                    managed_home=home,
                ).start()
                self.assertEqual(len(launched), 1)
                self.assertEqual(s2._browser_pid, 50001)
                self.assertTrue(s2._reused_managed_browser)
                self.assertEqual(new_tab_reqs, [])
                self.assertEqual(len(nav_urls), 1)
                s2.close()  # leaving s2 without terminate keeps singleton Chrome alive for s1
                self.assertIn(50001, alive_pids)

                # 3. Incompatible modes use separate profiles and preserve shared tabs.
                s3 = CDPLiveSession(
                    url="https://demo.playwright.dev/todomvc/",
                    headless=True,
                    show_cursor=False,
                    reuse_managed_browser=True,
                    managed_home=home,
                ).start()
                self.assertNotIn(50001, terminated)
                self.assertIn(50001, alive_pids)
                self.assertNotEqual(launched[0][2], launched[1][2])
                self.assertEqual(len(launched), 2)
                self.assertEqual(s3._browser_pid, 50002)
                s1.close(terminate_browser=False)
                s3.close(terminate_browser=True)
                self.assertNotIn(50002, alive_pids)

                # 4. Agent.start_session(..., reset=True) reuses alive cdp session without closing/reopening browser
                cfg = Config(home=home, save_screenshots=False, realtime_preview=False)
                ag = Agent(cfg, verbose=False)
                sess_a = ag.start_session(backend="cdp", url="https://demo.playwright.dev/todomvc/", preview=False)
                launches_before = len(launched)
                sess_b = ag.start_session(backend="cdp", url="https://demo.playwright.dev/todomvc/#/", preview=False, reset=True)
                self.assertIs(sess_a, sess_b)
                self.assertEqual(len(launched), launches_before)
                ag.close_session()

    def test_daemon_socket_unlink_preserves_newer_daemon_and_stop_waits(self) -> None:
        import os
        import signal as _sig
        import tempfile
        from fastcua import cli, daemon

        with tempfile.TemporaryDirectory() as tmpd:
            home = Path(tmpd)
            sp = home / "daemon.sock"
            pp = home / "daemon.pid"

            # 1. _cleanup_daemon_files removes owned files, but preserves newer daemon's socket & pid
            sp.write_text("old-sock")
            old_ino = sp.stat().st_ino
            pp.write_text(json.dumps({"pid": 1111, "ino": old_ino}))
            daemon._cleanup_daemon_files(sp, pp, my_pid=1111, my_sock_ino=old_ino)
            self.assertFalse(sp.exists())
            self.assertFalse(pp.exists())

            sp.write_text("new-sock")
            new_ino = sp.stat().st_ino
            self.assertNotEqual(new_ino, old_ino)
            pp.write_text(json.dumps({"pid": 2222, "ino": new_ino}))
            daemon._cleanup_daemon_files(sp, pp, my_pid=1111, my_sock_ino=old_ino)
            self.assertTrue(sp.exists())
            self.assertTrue(pp.exists())

            # 2. _stop_existing_daemon waits for old_pid exit and falls back to SIGTERM if stuck
            pp.write_text(json.dumps({"pid": 3333, "ino": new_ino}))
            alive = {"v": True}
            rpc_ops: list[str] = []
            kills: list[tuple[int, int]] = []

            def _fake_rpc(op, payload=None, timeout=120.0):
                rpc_ops.append(op)
                return {"ok": True}

            def _fake_kill(pid, sig):
                kills.append((pid, sig))
                if sig == _sig.SIGTERM:
                    alive["v"] = False

            with mock.patch.dict(os.environ, {"FASTCUA_HOME_DIR": tmpd}), \
                 mock.patch("fastcua.cli._rpc", side_effect=_fake_rpc), \
                 mock.patch("fastcua.cli._pid_alive", side_effect=lambda p: alive["v"] if p == 3333 else False), \
                 mock.patch("fastcua.cli.os.kill", side_effect=_fake_kill):
                self.assertTrue(cli._stop_existing_daemon(timeout_s=0.1))
            self.assertIn("stop", rpc_ops)
            self.assertIn((3333, _sig.SIGTERM), kills)
            self.assertFalse(sp.exists())
            self.assertFalse(pp.exists())

            # 3. _spawn_daemon rejects pings still answered by exclude_pid until new PID replies
            sp.write_text("live-sock")
            ping_seq = iter([
                {"ok": True, "pid": 3333},
                {"ok": True, "pid": 4444},
            ])
            with mock.patch.dict(os.environ, {"FASTCUA_HOME_DIR": tmpd}), \
                 mock.patch("fastcua.cli.subprocess.Popen"), \
                 mock.patch("fastcua.cli._rpc", side_effect=lambda op, payload=None, timeout=0.3: next(ping_seq)):
                self.assertTrue(cli._spawn_daemon(exclude_pid=3333))

    def test_takeover_closes_preview_and_session_when_browser_window_closed(self) -> None:
        from fastcua.agent import Agent
        from fastcua.session import BackgroundSession

        # 1. CDPLiveSession.has_live_window() detects 0-tab Chrome while preserving port=None mocks
        mock_only = CDPLiveSession(cdp_client=_FakeCDP(), show_cursor=False)
        mock_only.start()
        self.assertTrue(mock_only.has_live_window())
        mock_only.close()
        self.assertFalse(mock_only.has_live_window())

        c_owned = _FakeCDP()
        owned = CDPLiveSession(cdp_client=c_owned, port=9622, show_cursor=False)
        owned._owns_browser = True
        owned.start()
        with mock.patch(
            "fastcua.cdp_live.discover_tabs",
            side_effect=[
                (9622, [{"id": "T1", "url": "https://example.com/", "webSocketDebuggerUrl": "ws://127.0.0.1:9622/devtools/page/T1"}]),
                (9622, []),
            ],
        ):
            self.assertTrue(owned.has_live_window())
            self.assertFalse(owned.has_live_window())
        owned.close()

        # 2. During takeover, closing the controlled window auto-closes PreviewClient, session, and wait-resume
        for with_lock in (False, True):
            win_open = {"v": True}
            closed_events: list[str] = []

            class _ClosableBackend:
                def __init__(self) -> None:
                    self.input = _FakeInput()
                    self.port = 9622

                def is_alive(self) -> bool:
                    return True

                def has_live_window(self) -> bool:
                    return win_open["v"]

                def reveal_for_user(self) -> bool:
                    return True

                def hide_for_background(self) -> bool:
                    return True

                def capture_for_preview(self):
                    fr = Frame(np.zeros((100, 160, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
                    return fr, {"backend": "cdp", "url": "https://example.com/"}

                def capture(self):
                    fr = Frame(np.zeros((100, 160, 3), dtype=np.uint8), 0.0, 0.0, 1.0)
                    return fr, {"backend": "cdp", "url": "https://example.com/"}

                def close(self, *, terminate_browser: bool | None = None) -> None:
                    closed_events.append(f"backend_close:{terminate_browser}")

            class _TrackPreview:
                def set_paused(self, paused: bool) -> bool:
                    return True

                def update(self, *a, **kw) -> bool:
                    return True

                def close(self) -> None:
                    closed_events.append("preview_close")

            ag = Agent(Config(save_screenshots=False), verbose=False)
            if with_lock:
                ag._exec_lock = threading.Lock()
            sess = BackgroundSession(
                backend="cdp",
                backend_obj=_ClosableBackend(),
                cfg=ag.cfg,
                preview=_TrackPreview(),
                on_user_stop=ag._on_bg_user_stop,
            )
            ag.bg_session = sess
            wait_out: list[str] = []
            wt = threading.Thread(target=lambda: wait_out.append(sess.wait_for_resume_event(timeout_s=3.0)), daemon=True)
            wt.start()
            time.sleep(0.05)

            self.assertTrue(sess.takeover())
            time.sleep(0.1)
            win_open["v"] = False
            wt.join(timeout=3.0)
            self.assertEqual(wait_out, ["stopped"])
            self.assertFalse(ag.in_background)
            self.assertIn("preview_close", closed_events)
            self.assertIn("backend_close:None", closed_events)


if __name__ == "__main__":
    unittest.main()
