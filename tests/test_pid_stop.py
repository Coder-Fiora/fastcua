"""PID window isolation and explicit stop regressions. No desktop input or real applications."""
import io
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from fastcua import ax, bg_macos as bg, cli, daemon, mcp_server
from fastcua.agent import Agent
from fastcua.config import Config
from fastcua.geometry import Frame, Rect
from fastcua.session import BackgroundSession, WindowImageUnavailable


def test_pid_fresh_bundle_lookup_and_launch(monkeypatch):
    import AppKit
    import Foundation

    bundle = "com.apple.calculator"
    ws = Mock()
    ws.fullPathForApplication_.return_value = "/Applications/Calculator.app"
    ws.runningApplications.side_effect = AssertionError("stale process list")
    monkeypatch.setattr(AppKit, "NSWorkspace", SimpleNamespace(sharedWorkspace=lambda: ws))
    monkeypatch.setattr(Foundation, "NSBundle", SimpleNamespace(
        bundleWithPath_=lambda path: SimpleNamespace(bundleIdentifier=lambda: bundle)))
    apps = []
    running = Mock(return_value=apps)
    monkeypatch.setattr(AppKit, "NSRunningApplication", SimpleNamespace(
        runningApplicationsWithBundleIdentifier_=running))
    launch = Mock(return_value=SimpleNamespace(returncode=1, stderr="launch failed"))
    monkeypatch.setattr(bg.subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="launch failed"):
        bg.resolve_app_pid("计算器")
    launch.assert_called_once()
    assert launch.call_args.args[0] == ["open", "-g", "-b", bundle]
    for pid in (11, 12):
        apps.append(SimpleNamespace(processIdentifier=lambda pid=pid: pid, localizedName=lambda: "计算器",
                                    bundleIdentifier=lambda: bundle))
    with pytest.raises(ValueError, match="Ambiguous"):
        bg.resolve_app_pid("Calculator")
    apps.pop()
    for name in ("Calculator.app", "计算器", bundle):
        assert bg.resolve_app_pid(name) == 11
        running.assert_called_with(bundle)
    launch.assert_called_once()


def test_pid_window_wait_does_not_relaunch(monkeypatch):
    lookup = Mock(return_value=123)
    monkeypatch.setattr(bg, "resolve_app_pid", lookup)
    monkeypatch.setattr(bg, "window_info_for_pid", Mock(return_value=None))
    monkeypatch.setattr(bg, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 5])))
    with pytest.raises(RuntimeError, match="no capturable window"):
        bg.PidBackend("Calculator").start()
    assert lookup.call_count == 1


@pytest.fixture
def pid_window(monkeypatch):
    monkeypatch.setattr(bg, "_cg_slow", {})
    win = bg.WindowInfo(71, os.getpid(), "Calculator", "Main", Rect(0, 0, 230, 408))
    monkeypatch.setattr(bg, "resolve_app_pid", lambda name, **kw: win.pid)
    monkeypatch.setattr(bg, "window_info_for_pid", lambda pid, **kw: win)
    monkeypatch.setattr(bg, "window_info_by_id", lambda pid, wid: win if wid == win.window_id else None)
    monkeypatch.setattr(bg, "capture_window_by_id", lambda *args: Frame(np.zeros((408, 230, 3), np.uint8), 0, 0, 1))
    monkeypatch.setattr(bg, "_capture_window_file", Mock(side_effect=AssertionError("unexpected utility")))
    monkeypatch.setattr(bg.PidInput, "_post", Mock(side_effect=AssertionError("unexpected input")))
    monkeypatch.setattr(ax, "is_trusted", lambda: True)
    monkeypatch.setattr(ax, "app_element", lambda pid: {"AXWindows": [
        {"AXWindowNumber": 72, "AXTitle": "Other"}, {"AXWindowNumber": 71, "AXTitle": "Main"}]})
    monkeypatch.setattr(ax, "_attr", lambda el, attr: el.get(attr))
    monkeypatch.setattr(bg, "_ax_bounds", lambda el: Rect(0, 0, 230, 408))
    monkeypatch.setattr(ax, "walk", lambda root, **kw: [
        ax.AXNode(None, "AXButton", root["AXTitle"], "", "", "", Rect(10, 10, 80, 30), 0)])
    monkeypatch.setattr("fastcua.grounding.capture_active_window", Mock(side_effect=AssertionError("desktop")))
    return win


def test_pid_read_only_requires_fresh_observation(pid_window, tmp_path, capsys):
    cfg = Config(home=tmp_path, realtime_preview=False, auto_script=False)
    ag = Agent(cfg)
    pid_window.bounds = Rect(0, 0, 39, 103)
    for alias in ("Calculator", "计算器", "com.apple.calculator"):
        assert cli.dispatch(["observe", "--backend", "pid", "--app", alias], cfg, agent=ag) == 0
        out = capsys.readouterr().out
        assert "read-only AX" in out and "Main" in out and "Other" not in out
        if alias == "Calculator":
            sess = ag.bg_session
        assert ag.bg_session is sess and ag.session_status()["ax_only"]
    for arg in ("--shot", "--ocr", "--ocr-fast", "--som"):
        assert cli.dispatch(["observe", arg], cfg, agent=ag) == 1
    obj = sess.backend_obj
    with pytest.raises(WindowImageUnavailable):
        obj.input.hotkey("2")
    pid_window.bounds = Rect(0, 0, 230, 408)
    _, stale = sess.capture_for_preview()
    assert cli.dispatch(["act", '[{"action":"type","text":"2"}]', "--no-observe",
                         "--backend", "pid", "--app", "计算器"], cfg, agent=ag) == 1
    assert "read-only" in capsys.readouterr().out
    pid_window.bounds = Rect(0, 0, 39, 103)
    with pytest.raises(WindowImageUnavailable):
        obj.capture()
    pid_window.bounds = Rect(0, 0, 230, 408)
    obj.acknowledge_observation(stale)
    with pytest.raises(WindowImageUnavailable):
        obj.input.hotkey("2")
    assert cli.dispatch(["observe", "--shot", "--no-ocr"], cfg, agent=ag) == 0
    assert (tmp_path / "tmp/observe.jpg").read_bytes().startswith(b"\xff\xd8")
    assert not ag.session_status()["ax_only"]
    assert obj._verify_bound_window() is pid_window
    ag.close_session()


def test_pid_ambiguous_ax_and_small_window(pid_window, monkeypatch):
    a, b = {"AXTitle": "Main"}, {"AXTitle": "Main"}
    monkeypatch.setattr(ax, "app_element", lambda pid: {"AXWindows": [a, b]})
    assert bg._bound_ax_window(pid_window.pid, pid_window) is None
    pid_window.bounds = Rect(1, 2, 210, 46)
    monkeypatch.setattr(bg, "_ax_bounds", lambda win: pid_window.bounds if win is a else None)
    assert bg._bound_ax_window(pid_window.pid, pid_window) is a
    assert not bg._is_thumbnail(pid_window)
    pid_window.bounds = Rect(0, 0, 39, 103)
    monkeypatch.setattr(ax, "app_element", lambda pid: {"AXWindows": [{"AXTitle": "Other"}]})
    monkeypatch.setattr(bg, "_ax_bounds", lambda win: None)
    assert bg._bound_ax_window(pid_window.pid, pid_window) is None


@pytest.mark.parametrize("attribute", ["AXHidden", "AXMinimized"])
def test_hidden_pid_rejects_input_even_with_cached_pixels(pid_window, monkeypatch, attribute):
    pid_window.on_screen = False
    root = {"AXWindowNumber": 71, "AXMinimized": attribute == "AXMinimized"}
    monkeypatch.setattr(ax, "app_element", lambda pid: {"AXWindows": [root], "AXHidden": attribute == "AXHidden"})
    obj = bg.PidBackend("Calculator").start()
    with pytest.raises(WindowImageUnavailable):
        obj.input.hotkey("2")
    assert obj.image_unavailable


def test_pid_first_frame_late_or_hidden(pid_window, monkeypatch, tmp_path):
    obj = bg.PidBackend("Calculator").start()
    sess = BackgroundSession(backend="pid", backend_obj=obj, cfg=Config(home=tmp_path))
    frame = Frame(np.zeros((408, 230, 3), np.uint8), 0, 0, 1)
    monkeypatch.setattr(bg, "capture_window_by_id", Mock(side_effect=[
        WindowImageUnavailable("late"), frame, WindowImageUnavailable("hidden")]))
    monkeypatch.setattr(sess, "ax_nodes", lambda: [])
    assert sess.initial_frame() is frame
    pid_window.on_screen = False
    with pytest.raises(WindowImageUnavailable):
        obj.capture()
    assert obj.image_unavailable


def test_stalled_capture_does_not_publish_late_pixels(pid_window, monkeypatch):
    release = threading.Event()
    late = Frame(np.ones((408, 230, 3), np.uint8), 0, 0, 1)
    fresh = Frame(np.zeros((408, 230, 3), np.uint8), 0, 0, 1)
    monkeypatch.setattr(bg, "_CG_TIMEOUT_S", 0.05)
    monkeypatch.setattr(bg, "capture_window_by_id", lambda *args: (release.wait(3), late)[1])
    fallback = Mock(return_value=fresh)
    monkeypatch.setattr(bg, "_capture_window_file", fallback)
    try:
        assert bg._capture_pid_window(pid_window) is fresh
        fallback.assert_called_once_with(pid_window)
    finally:
        release.set()


def test_pid_timeout_utility_is_bound_to_window(monkeypatch):
    import Quartz
    from PIL import Image

    win = bg.WindowInfo(71, 42, "Calculator", "Main", Rect(1, 2, 230, 408))
    monkeypatch.setattr(Quartz, "CGPreflightScreenCaptureAccess", lambda: True)
    monkeypatch.setattr(bg, "window_info_by_id", lambda pid, wid: win)
    def capture(cmd, **kw):
        assert cmd[:-1] == ["/usr/sbin/screencapture", "-x", "-o", "-l", "71"]
        assert kw["timeout"] <= 2 and kw["check"]
        Image.new("RGB", (460, 816)).save(cmd[-1])
    monkeypatch.setattr(bg.subprocess, "run", capture)
    assert bg._capture_window_file(win).screen_rect == win.bounds
    monkeypatch.setattr(bg, "window_info_by_id", Mock(side_effect=[win, None]))
    with pytest.raises(WindowImageUnavailable, match="changed"):
        bg._capture_window_file(win)
    win.window_id = 0
    with pytest.raises(WindowImageUnavailable):
        bg._capture_window_file(win)


def test_rpc_timeout_does_not_relaunch_pid_locally(monkeypatch, tmp_path):
    monkeypatch.setenv("FASTCUA_HOME_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "_ensure_daemon", lambda: True)
    monkeypatch.setattr(cli, "_rpc", Mock(side_effect=TimeoutError()))
    monkeypatch.setattr(cli, "dispatch", Mock(side_effect=AssertionError("unexpected local retry")))
    assert cli.main(["observe", "--backend", "pid", "--app", "Calculator"]) == 1


_S0 = ["run", "把音量调到 30%", "--no-skills"]
_OBSERVE = ["observe", "--backend", "pid", "--app", "Calculator", "--no-preview"]


def _rpc(argv, **kw):
    return cli._rpc("cli", {"argv": argv, **kw}, timeout=5)


@pytest.fixture
def isolated_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("FASTCUA_HOME_DIR", str(tmp_path))
    monkeypatch.setenv("FASTCUA_SAVE_SCREENSHOTS", "0")
    monkeypatch.setenv("FASTCUA_REALTIME_PREVIEW", "0")
    monkeypatch.delenv("FASTCUA_NO_DAEMON", raising=False)
    ag = Agent(Config(home=tmp_path))
    monkeypatch.setattr(ag.safety, "start_hotkey", lambda: False)
    monkeypatch.setattr(ag, "observe", Mock(side_effect=AssertionError("unexpected desktop capture")))
    def execute(step, **kwargs):
        assert step.reason.startswith("auto-script:")
        assert ag._require_live_bg_session() is None
        return SimpleNamespace(ok=True, msg="S0 intercepted")
    monkeypatch.setattr(ag, "execute", Mock(side_effect=execute))
    return ag


@pytest.fixture
def server(monkeypatch, isolated_agent):
    # Keep Unix socket paths short even under macOS's long pytest temporary root.
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        home = Path(work)
        monkeypatch.setenv("FASTCUA_HOME_DIR", work)
        monkeypatch.setattr(daemon, "Agent", lambda *a, **kw: isolated_agent)
        monkeypatch.setattr(daemon.signal, "signal", lambda *a: None)
        monkeypatch.setattr("fastcua.capture.stop_sck", lambda: None)
        monkeypatch.setattr(cli, "_spawn_daemon", Mock(side_effect=AssertionError("unexpected restart")))
        thread = threading.Thread(target=daemon.serve, args=(home,), daemon=True)
        thread.start()
        for _ in range(200):
            if daemon.pid_path(home).exists():
                break
            time.sleep(0.01)
        assert cli._rpc("ping", timeout=1)["pid"] == os.getpid()
        try:
            yield isolated_agent
        finally:
            cli._rpc("stop", timeout=1)
            thread.join(3)
            assert not thread.is_alive()


def _assert_s0(ag):
    assert not cli._active_session_path().exists()
    assert cli.main(_S0) == 0
    assert ag.execute.call_count == 1
    assert ag.bg_session is None and not ag.target_lost
    assert not cli._active_session_path().exists()


def test_daemon_stop_late_client_and_new_failure(server, monkeypatch):
    assert cli.main(["session", "stop"]) == 0
    assert _rpc(["act", "[]"], expected_session_id="retired")["code"] == 1
    _assert_s0(server)
    monkeypatch.setattr(BackgroundSession, "start_from_options", Mock(side_effect=RuntimeError("offline")))
    assert cli.main(_OBSERVE) == 1
    assert server.session_status()["state"] == "disconnected"
    assert cli._read_active_session_marker()["state"] == "disconnected"
    assert _rpc(["act", "[]", "--close-session"], expected_session_id="retired")["code"] == 1
    assert cli.main(_S0) == 1 and server.execute.call_count == 1
    assert _rpc(_S0)["code"] == 1 and server.execute.call_count == 1
    assert cli.main(["session", "stop"]) == 0
    server.execute.reset_mock()
    _assert_s0(server)


def test_daemon_disconnect_preserves_current_binding(server):
    obj = SimpleNamespace(is_alive=lambda: True)
    sess = BackgroundSession(backend="pid", backend_obj=obj, cfg=server.cfg)
    server.bg_session = sess
    assert _rpc(["act", "[]", "--no-observe"])["code"] == 0
    assert _rpc(["act", "[]"], expected_session_id="old")["code"] == 1
    assert cli._read_active_session_marker()["session_id"] == sess.session_id
    obj.is_alive = lambda: False
    assert cli.main(_S0) == 1 and server.execute.call_count == 0
    assert cli._read_active_session_marker()["state"] == "disconnected"
    assert cli.main(["session", "stop"]) == 0
    _assert_s0(server)


def test_takeover_lost_window_does_not_enable_desktop(isolated_agent):
    ag = isolated_agent
    obj = SimpleNamespace(is_alive=lambda: False, close=Mock())
    sess = BackgroundSession(backend="pid", backend_obj=obj, cfg=ag.cfg, on_user_stop=ag._on_bg_user_stop)
    ag.bg_session = sess
    sess.paused = True
    sess._paused_mirror_loop()
    obj.close.assert_called_once()
    assert ag.session_status()["state"] == "disconnected"
    with pytest.raises(RuntimeError, match="disconnected"):
        _ = ag.active_input
    assert ag.request_session_stop()
    assert ag.finish_session_stop()
    assert ag.active_input is ag.input


@pytest.mark.parametrize("phase", ["connect", "first_frame", "execute"])
def test_daemon_stop_during_work(server, monkeypatch, phase):
    entered, release = threading.Event(), threading.Event()
    closed = []
    def block():
        entered.set()
        assert release.wait(4)

    def startup(*a, **kw):
        if phase == "connect":
            block()
            raise RuntimeError("late connection failure")
        def capture():
            block()
            return Frame(np.zeros((30, 50, 3), np.uint8), 0, 0, 1), {}
        obj = SimpleNamespace(close=lambda: closed.append(True), capture=capture)
        sess = BackgroundSession(backend="pid", backend_obj=obj, cfg=server.cfg)
        sess.initial_frame()
        return sess

    monkeypatch.setattr(BackgroundSession, "start_from_options", startup)
    if phase == "execute":
        server.bg_session = BackgroundSession(backend="pid", backend_obj=SimpleNamespace(
            close=lambda: closed.append(True)), cfg=server.cfg, on_user_stop=server._on_bg_user_stop)
        def act(*a, **kw):
            block()
            server.safety.reset()
            raise AssertionError("a cancelled request was rearmed")
        monkeypatch.setattr(cli, "cmd_act", act)
    argv = ["act", "[]"] if phase == "execute" else _OBSERVE
    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(_rpc, argv)
        try:
            assert entered.wait(2)
            assert _rpc(["session", "stop"])["code"] == 0
            assert not cli._active_session_path().exists()
            new = pool.submit(_rpc, _S0)
        finally:
            release.set()
        assert old.result()["code"] == 1
        assert new.result()["code"] == 0
    assert server.execute.call_count == 1 and not server.target_lost
    assert not cli._active_session_path().exists()
    assert len(closed) == int(phase != "connect")


@pytest.mark.parametrize("busy", ["start", "act"])
def test_mcp_stop_cancels_old_jobs_but_accepts_next_run(isolated_agent, monkeypatch, busy):
    ag = isolated_agent
    entered, release, done = (threading.Event() for _ in range(3))
    replies = {}
    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(4)
        raise RuntimeError("late failure")
    if busy == "act":
        ag.bg_session = BackgroundSession(backend="pid", backend_obj=object(), cfg=ag.cfg,
                                          on_user_stop=ag._on_bg_user_stop)
        monkeypatch.setattr(cli, "cmd_act", blocked)
        first = ("fastcua_act", {"steps": []})
    else:
        monkeypatch.setattr(BackgroundSession, "start_from_options", blocked)
        first = ("fastcua_session", {"action": "start", "backend": "pid", "app": "Calculator"})
    requests = [
        first, ("fastcua_run", {"task": _S0[1]}), ("fastcua_session", {"action": "stop"}),
        ("fastcua_run", {"task": _S0[1], "no_skills": True}),
    ]

    def read(stream):
        if not requests:
            release.set()
            assert done.wait(4)
            return None, "ndjson"
        if len(requests) == 3:
            assert entered.wait(2)
        name, args = requests.pop(0)
        return {"method": "tools/call", "id": 4 - len(requests),
                "params": {"name": name, "arguments": args}}, "ndjson"

    def write(stream, msg, mode):
        replies[msg["id"]] = msg["result"]
        if msg["id"] == 4:
            done.set()

    monkeypatch.setattr(mcp_server, "_read_message", read)
    monkeypatch.setattr(mcp_server, "_write_message", write)
    mcp_server.serve(in_s=io.BytesIO(), out_s=io.BytesIO(), agent=ag)
    assert [replies[i]["isError"] for i in range(1, 5)] == [True, True, False, False]
    assert "auto-routed" in replies[4]["content"][0]["text"]
    assert ag.execute.call_count == 1


@pytest.mark.parametrize("busy", [False, True])
def test_hud_stop_retires_marker_even_between_rpcs(server, monkeypatch, busy):
    sess = BackgroundSession(backend="pid", backend_obj=object(), cfg=server.cfg,
                             on_user_stop=server._on_bg_user_stop)
    server.bg_session = sess
    assert _rpc(["act", "[]", "--no-observe"])["code"] == 0
    assert cli._read_active_session_marker()["session_id"] == sess.session_id
    if busy:
        entered, release = threading.Event(), threading.Event()

        def wait_for_stop(*a, **kw):
            entered.set()
            assert release.wait(3)
            server.safety.check_cancelled()
            return 0

        monkeypatch.setattr(cli, "cmd_act", wait_for_stop)
        with ThreadPoolExecutor(max_workers=1) as pool:
            old = pool.submit(_rpc, ["act", "[]"], expected_session_id=sess.session_id)
            try:
                assert entered.wait(2)
                sess._handle_stop()
                assert not cli._active_session_path().exists()
            finally:
                release.set()
            assert old.result()["code"] == 1
    else:
        sess._handle_stop()
    assert _rpc(["act", "[]"], expected_session_id=sess.session_id)["code"] == 1
    _assert_s0(server)


def test_cg_timeout_cooldown_fresh_fallback(pid_window, monkeypatch):
    monkeypatch.setattr(bg, "_CG_TIMEOUT_S", 0.02)
    release = threading.Event()
    native = Mock(side_effect=lambda *a: release.wait(2))
    file_capture = Mock(side_effect=["first", "second"])
    monkeypatch.setattr(bg, "capture_window_by_id", native)
    monkeypatch.setattr(bg, "_capture_window_file", file_capture)
    try:
        assert bg._capture_pid_window(pid_window) == "first"
        assert bg._capture_pid_window(pid_window) == "second"
        assert native.call_count == 1 and file_capture.call_count == 2
        bg._cg_slow[(pid_window.pid, pid_window.window_id)] = 0
        native.side_effect = None
        native.return_value = "native"
        assert bg._capture_pid_window(pid_window) == "native"
    finally:
        release.set()


def test_pin_window_cli_mcp_and_input_guard(pid_window, tmp_path, monkeypatch, capsys):
    main = pid_window
    other = bg.WindowInfo(72, main.pid, main.owner, main.title, main.bounds)
    wins = [main, other]
    lookup = Mock(return_value=main.pid)
    monkeypatch.setattr(bg, "resolve_app_pid", lookup)
    monkeypatch.setattr(bg, "windows_for_pid", lambda pid: list(wins))
    monkeypatch.setattr(bg, "window_info_by_id",
                        lambda pid, wid: next((w for w in wins if w.window_id == wid and w.pid == pid), None))
    cfg = Config(home=tmp_path, realtime_preview=False, auto_script=False)
    ag = Agent(cfg)
    text, error, _ = mcp_server._call_tool("fastcua_session", {"action": "windows", "app": "Calculator"}, ag, cfg)
    assert not error and [w["window_id"] for w in json.loads(text)] == [71, 72]
    assert ag.bg_session is None
    args = {"action": "start", "app": "Calculator", "window_id": 72, "preview": False}
    text, error, _ = mcp_server._call_tool("fastcua_session", args, ag, cfg)
    assert not error and json.loads(text)["window_id"] == 72
    sess = ag.bg_session
    assert sess.info_dict()["capture_ms"] is not None
    with pytest.raises(RuntimeError, match="Frontmost"):
        sess.input.hotkey("2")
    wins.reverse()
    assert sess.backend_obj._verify_bound_window() is other
    assert cli.dispatch(["observe", "--app", "Calculator", "--window-id", "72", "--no-ocr"], cfg, agent=ag) == 0
    assert ag.bg_session is sess
    assert cli.dispatch(["session", "start", "--app", "Calculator", "--window-id", "71"], cfg, agent=ag) == 0
    assert ag.bg_session is not sess and ag.bg_session.backend_obj.window_id == 71
    wins.remove(main)
    assert not ag.in_background
    with pytest.raises(RuntimeError, match="disconnected"):
        _ = ag.active_input
    ag.close_session()
    with pytest.raises(RuntimeError, match="does not belong"):
        bg.PidBackend("Calculator", window_id=71).start()
    assert all(not call.kwargs["launch"] for call in lookup.call_args_list)
