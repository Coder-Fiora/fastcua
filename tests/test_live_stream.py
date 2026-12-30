"""Focused regressions for preview isolation and cancelled commands. No OS input."""
import io
import json
import threading
import time
from types import SimpleNamespace

import pytest

from fastcua import cdp_live, cli, mcp_server, preview
from fastcua.agent import Agent
from fastcua.config import Config
from fastcua.realtime import auto_select_backend
from fastcua.ril import RILAction, RILStreamParser, RILTypeDelta
from fastcua.safety import Aborted, Safety


def client(stdout=(), **callbacks):
    proc = SimpleNamespace(stdin=io.BytesIO(), stdout=stdout, poll=lambda: None,
                           wait=lambda **kw: 0, terminate=lambda: None)
    return preview.PreviewClient(proc_factory=lambda cmd: proc, **callbacks)


def test_live_stream_discards_inflight_target_and_planner_image(monkeypatch):
    started, release, painted = (threading.Event() for _ in range(3))
    obj = SimpleNamespace(_active_target_id="A", _active_ws_url="ws-A")

    class Stream:
        poller = None

        def __init__(self, url):
            self.url = url

        def read(self):
            if self.url == "ws-A":
                started.set()
                release.wait(1)
            return self.url, time.monotonic()

        def close(self):
            pass

    monkeypatch.setattr(preview, "_PageStream", Stream)
    sent = []

    def record(payload):
        sent.append(payload)
        if payload["cmd"] == "frame" and len(sent) >= 4:
            painted.set()
        return True

    with client() as hud:
        monkeypatch.setattr(hud, "_send_payload", record)
        hud.start_stream(obj, backend="cdp", fps=20, revision=lambda: 0)
        assert started.wait(1)
        hud.update(b"stale")
        obj._active_target_id, obj._active_ws_url = "B", "ws-B"
        release.set()
        assert hud.wait_for_frame(1)
        hud.update(cursor=(0.4, 0.2), click=True)
        assert painted.wait(1)
    assert sent[0]["cmd"] == "clear"
    assert {p["jpg"] for p in sent if "jpg" in p} == {"ws-B"}
    assert not hud._stream.is_alive()


def test_stop_bypasses_blocked_resume():
    entered, release, stopped = (threading.Event() for _ in range(3))

    def commands():
        yield b"RESUME\n"
        entered.wait(1)
        yield b"STOP\n"

    def resume():
        entered.set()
        release.wait(2)

    with client(commands(), on_resume=resume, on_stop=stopped.set):
        try:
            assert entered.wait(1) and stopped.wait(0.5)
        finally:
            release.set()


def test_cancelled_epoch_survives_reset():
    safety = Safety()
    with safety.request(safety.stop_epoch):
        safety.kill()
        with pytest.raises(Aborted):
            safety.reset()
    with safety.request(safety.stop_epoch):
        safety.reset()


@pytest.mark.parametrize("cmd", ['«type!"A"bad»', '<<type!"A"bad>>', '«cl\nick!1,2»', '<<c\n!1,2>>'])
def test_invalid_command_precedes_trailing_actions(cmd):
    p = RILStreamParser()
    events = [ev for char in cmd + "«click!1,2»«done!»" for ev in p.feed(char)]
    first = next(ev for ev in events if isinstance(ev, RILAction))
    assert first.op == "invalid"
    if "type" in cmd:
        assert first.streamed and [ev.text for ev in events if isinstance(ev, RILTypeDelta)] == ["A"]


def test_search_within_vm_and_live_routing(monkeypatch):
    for app in ("logs", "Excel"):
        choice = auto_select_backend(f"Search {app} within my Windows 11 VM",
                                     default_vm_url="http://127.0.0.1:9911")
        assert choice.backend == "vm"
    monkeypatch.setattr(cli, "_read_active_session_marker", lambda: {"state": "active"})
    monkeypatch.setattr(cli, "cmd_live", lambda *a: pytest.fail("implicit standalone live"))
    assert cli.main(["live", "点击确定"]) == 1


def test_managed_reset_pinned_among_identical_urls(monkeypatch):
    url = "https://example.test/work"
    tabs = [{"url": url, "id": k, "webSocketDebuggerUrl": "ws-" + k} for k in "CBA"]
    monkeypatch.setattr(cdp_live, "discover_tabs", lambda **kw: (9000, tabs))
    writes = []

    def call(method, params=None):
        if method == "Page.reload":
            writes.append(method)
        if method == "Page.getFrameTree":
            return {"frameTree": {"frame": {"loaderId": str(len(writes))}}}
        if method == "Runtime.evaluate":
            if "document.readyState" in params["expression"]:
                return {"result": {"value": json.dumps({"href": url, "rs": "complete"})}}
            return {"exceptionDetails": {"text": "marker failed"}}
        return {}

    obj = cdp_live.CDPLiveSession(port=9000, cdp_client=SimpleNamespace(ws_url="ws-A", call=call),
                                  show_cursor=False)
    obj._owns_browser = obj._managed_singleton = True
    obj._active_target_id = "A"
    monkeypatch.setattr(obj, "page_info", lambda: {"url": url})
    monkeypatch.setattr(obj, "_activate_tab", lambda *a: pytest.fail("cross-tab activation"))
    obj.navigate(url, timeout_s=0.3, force_reload=True)
    assert obj._active_target_id == "A" and writes == ["Page.reload"]


def test_mcp_failed_setup_cancels_followers_and_bad_args_do_not_kill_worker(monkeypatch, tmp_path):
    ag = Agent(Config(home=tmp_path), verbose=False)
    entered, release, done = (threading.Event() for _ in range(3))
    replies = {}

    def start(**kw):
        entered.set()
        release.wait(2)
        raise RuntimeError("401")

    monkeypatch.setattr(ag, "start_session", start)
    monkeypatch.setattr(cli, "cmd_act", lambda *a, **kw: pytest.fail("unbound input"))
    requests = [
        ("fastcua_session", {"action": "start", "backend": "vm"}),
        ("fastcua_act", {"steps": []}),
        ("fastcua_locate", {"index": "abc"}),
        ("fastcua_skills", {"action": "list"}),
    ]

    def read(stream):
        if not requests:
            release.set()
            assert done.wait(3)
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
    assert [replies[i]["isError"] for i in range(1, 5)] == [True, True, True, False]
    assert "failed to start" in replies[2]["content"][0]["text"]


def test_start_cancelled_during_first_capture(monkeypatch, tmp_path):
    from fastcua.session import BackgroundSession
    ag = Agent(Config(home=tmp_path), verbose=False)
    closed = []

    def startup(*args, **kwargs):
        ag.safety.kill()
        return SimpleNamespace(close=lambda: closed.append(True))

    monkeypatch.setattr(BackgroundSession, "start_from_options", startup)
    with ag.safety.request(ag.safety.stop_epoch), pytest.raises(Aborted):
        ag.start_session(backend="vm")
    assert closed == [True] and ag.bg_session is None
    with pytest.raises(RuntimeError, match="target unavailable"):
        _ = ag.active_input


@pytest.mark.parametrize("action", ["click", "type"])
def test_uncertain_ax_write_does_not_retry_with_mouse(monkeypatch, tmp_path, action):
    from fastcua import ax
    from fastcua.plan import Step
    ag = Agent(Config(home=tmp_path, prefer_ax_actions=True), verbose=False)
    ag.safety.check = lambda: None
    ag.input.click = lambda *a: pytest.fail("duplicate mouse input")
    node = SimpleNamespace(role="AXButton", is_text_input=True)
    hit = SimpleNamespace(node=node, x=3, y=4)
    monkeypatch.setattr(ax, "actions_of", lambda n: ["AXPress"])
    monkeypatch.setattr(ax, "press", lambda n: False)
    monkeypatch.setattr(ax, "set_value", lambda n, t: True)
    monkeypatch.setattr(ax, "get_value_str", lambda n: "stale")
    with pytest.raises(RuntimeError, match="refusing duplicate"):
        ag._act(Step(action, text="new", replace=True), hit, None)


def test_mcp_eof_drops_queued_write(monkeypatch, tmp_path):
    ag = Agent(Config(home=tmp_path), verbose=False)
    started = threading.Event()
    calls = []
    messages = iter(["fastcua_observe", "fastcua_act"])

    def read(stream):
        name = next(messages, None)
        if name is None:
            assert started.wait(2)
            return None, "ndjson"
        return {"method": "tools/call", "id": name, "params": {"name": name}}, "ndjson"

    def call(name, *args):
        calls.append(name)
        started.set()
        ag.safety._killed.wait(2)
        return "ok", False, None

    monkeypatch.setattr(mcp_server, "_read_message", read)
    monkeypatch.setattr(mcp_server, "_call_tool", call)
    mcp_server.serve(in_s=io.BytesIO(), out_s=io.BytesIO(), agent=ag)
    assert calls == ["fastcua_observe"]


@pytest.mark.parametrize("platform,expected", [("darwin", True), ("linux", False)])
def test_isolated_chromium_keychain_flags(monkeypatch, tmp_path, platform, expected):
    from unittest.mock import Mock
    spawn = Mock(return_value=SimpleNamespace(pid=12345, terminate=lambda: None, wait=lambda **kw: 0))
    monkeypatch.setattr(cdp_live, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(cdp_live, "find_chromium_binary", lambda: "/mock/Chromium")
    monkeypatch.setattr(cdp_live.subprocess, "Popen", spawn)
    monkeypatch.setattr(cdp_live, "_PersistentCDP", lambda *a, **kw: SimpleNamespace(
        call=lambda *a, **kw: {}, close=lambda: None))
    obj = cdp_live.CDPLiveSession(managed_home=tmp_path, headless=True, show_cursor=False)
    monkeypatch.setattr(obj, "_wait_ws_url", lambda port: "ws://mock")
    with obj:
        cmd = spawn.call_args.args[0]
        assert cmd.count("--use-mock-keychain") == int(expected)
        assert "--headless=new" in cmd and cmd[-1] == "about:blank"
        assert f"--user-data-dir={obj._tmp_dir}" in cmd
    assert spawn.call_count == 1


@pytest.mark.parametrize("image,expected", [
    ((1920, 1080), (340, 191)), ((1024, 768), (293, 220)),
    ((720, 1280), (124, 220)), ((2560, 1080), (340, 143)),
])
def test_hud_fits_full_frame(image, expected):
    assert preview._fit_size(*image, 340, 220) == expected


def test_cli_uses_own_agy_through_short_lived_shell(monkeypatch):
    from fastcua import preview_owner
    rows = """
        77 1 ttys001 /bin/zsh
        88 77 ttys001 /Users/test/.local/bin/agy
        89 88 ?? /bin/sh
        90 89 ?? /bin/zsh
        91 1 ttys002 agy
    """
    assert preview_owner._ancestor(rows, 90) == 88
    assert preview_owner._ancestor(rows, 77) == 77
    assert preview_owner._ancestor(rows, 1) == 0
    sent = []
    monkeypatch.setattr(preview_owner, "caller_pid", lambda: 88)
    monkeypatch.setattr(cli, "_ensure_daemon", lambda: True)
    monkeypatch.setattr(cli, "_read_active_session_marker", lambda: None)
    monkeypatch.delenv("FASTCUA_NO_DAEMON", raising=False)

    def rpc(op, payload, timeout):
        sent.append(payload["preview_owner_pid"])
        return {"code": 0, "out": ""}

    monkeypatch.setattr(cli, "_rpc", rpc)
    assert cli.main(["session", "start", "--backend", "cdp"]) == 0
    assert cli.main(["observe", "--preview"]) == 0
    assert sent == [88, 88]


def test_caller_exit_detaches_only_its_hud():
    import subprocess
    import sys
    from fastcua.session import BackgroundSession
    stopped = threading.Event()
    with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                          stdin=subprocess.PIPE) as owner, client(on_stop=stopped.set) as hud:
        sess = BackgroundSession(backend="cdp", backend_obj=object(), cfg=Config(), preview=hud)
        hud.watch_owner(owner.pid, sess._owner_exited)
        assert not hud._stop.wait(0.05)
        owner.stdin.close()
        owner.wait(timeout=2)
        assert hud._stop.wait(2)
        assert sess.preview is None and sess.is_alive() and not stopped.is_set()
        sess.preview = replacement = object()
        sess._owner_exited(hud)
        assert sess.preview is replacement
