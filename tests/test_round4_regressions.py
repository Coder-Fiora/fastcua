"""Round-4 Neon acceptance regression tests (Items 01–12).

All tests use deterministic doubles, counters, and threading barriers/events
and never send input to real user desktop applications.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.request
from unittest import mock

import numpy as np
import pytest

from fastcua.geometry import Frame, Rect
from fastcua.plan import Step


def _mkframe(w: int = 400, h: int = 300, val: int = 40) -> Frame:
    return Frame(np.full((h, w, 3), val, np.uint8), 0.0, 0.0, 1.0)


def _u(scheme: str, host: str, path: str = "") -> str:
    return f"{scheme}://{host}{path}"


# =====================================================================
# Item 01 (P0): CLI stdin forwarding + stale/idle/corrupted marker fail-closed
# =====================================================================

def test_r4_01_cli_stdin_materialized_and_disconnected_markers_fail_closed(monkeypatch, tmp_path, capsys):
    from fastcua import cli as cli_mod
    from fastcua import daemon as daemon_mod

    monkeypatch.setenv("FASTCUA_HOME_DIR", str(tmp_path))
    marker_path = tmp_path / "active_session.json"

    marker_path.write_text(json.dumps({
        "session_id": "sess-cdp-1",
        "backend": "cdp",
        "state": "active",
    }), encoding="utf-8")

    rpc_calls: list[tuple[str, dict | None]] = []
    dispatch_calls = {"n": 0}
    monkeypatch.setattr(cli_mod, "_ensure_daemon", lambda: True)
    monkeypatch.setattr(
        cli_mod,
        "_rpc",
        lambda op, payload=None, timeout=120.0: (rpc_calls.append((op, payload)), {"rc": 0, "out": "ok\n"})[1],
    )
    monkeypatch.setattr(cli_mod, "dispatch", lambda *a, **kw: (dispatch_calls.__setitem__("n", dispatch_calls["n"] + 1), 0)[1])
    monkeypatch.setattr(cli_mod.sys, "stdin", io.StringIO('[{"action":"wait","text":"0.01"}]'))

    rc = cli_mod.main(["act", "-"])
    assert rc == 0
    assert dispatch_calls["n"] == 0
    assert len(rpc_calls) == 1
    op, payload = rpc_calls[0]
    assert op == "cli" and payload is not None
    assert payload["argv"][0] == "act"
    assert '"action":"wait"' in payload["argv"][1]

    monkeypatch.setattr(cli_mod.sys, "stdin", io.StringIO('[{"action":"wait","text":"0.01"}]'))
    rc_nodaemon = cli_mod.main(["--no-daemon", "act", "-"])
    assert rc_nodaemon == 1
    assert dispatch_calls["n"] == 0
    capsys.readouterr()

    daemon_mod._mark_active_session_disconnected(
        marker_path,
        my_pid=os.getpid(),
        reason="daemon_idle_exit",
        session_id="sess-cdp-1",
        backend="cdp",
    )
    data = json.loads(marker_path.read_text(encoding="utf-8"))
    assert data["state"] == "disconnected"
    assert data["reason"] == "daemon_idle_exit"

    for cmd in (
        ["act", "[]"],
        ["observe"],
        ["run", "--realtime", "click submit"],
    ):
        assert cli_mod.main(cmd) == 1
    assert dispatch_calls["n"] == 0

    marker_path.write_text("{corrupt-json", encoding="utf-8")
    assert cli_mod.main(["act", "[]"]) == 1
    assert cli_mod.main(["observe"]) == 1
    assert dispatch_calls["n"] == 0


# =====================================================================
# Item 02 (P0): VM param rematch / token / --vm-allow-insecure-http never falls to desktop
# =====================================================================

def test_r4_02_vm_routing_and_rematch_fail_closed_no_desktop_fallback(monkeypatch, tmp_path):
    import fastcua.agent as agent_mod
    from fastcua.config import Config
    from fastcua.realtime import auto_select_backend

    # --vm-allow-insecure-http without vm_url fails closed (refuses local desktop fallback)
    with pytest.raises(ValueError, match="VM backend requires"):
        auto_select_backend("点击确定", vm_allow_insecure_http=True)

    # --vm-allow-insecure-http with default_vm_url routes to vm
    vm_u = _u("http", "127.0.0.1:9911")
    sel = auto_select_backend("点击确定", default_vm_url=vm_u, vm_allow_insecure_http=True)
    assert sel.backend == "vm"

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    a = agent_mod.Agent(cfg, verbose=False)

    host_caps = {"n": 0}
    monkeypatch.setattr(agent_mod, "capture", lambda *args, **kw: (host_caps.__setitem__("n", host_caps["n"] + 1), _mkframe())[1])

    class _FakeVMSess:
        def __init__(self, url: str, token: str):
            self.backend = "vm"
            self.backend_name = "vm"
            self.session_id = f"vm-{token}"
            self.vm_url = url
            self.vm_name = None
            self.vm_token = token
            self._vm_token = token
            self.vm_allow_insecure_http = True
            self.app = None
            self.app_name = ""
            self.browser = ""
            self.cdp_port = None
            self.headless = False
            self.hide_window = False
            self.virtual_display = False
            self.url = None
            self._alive = True
            self.closed = False

        def is_alive(self):
            return self._alive

        def capture(self):
            return (_mkframe(), {"backend": "vm"})

        def close(self, **kw):
            self.closed = True
            self._alive = False

    def _fake_create_bg(**kw):
        url = kw.get("vm_url", "")
        tok = kw.get("vm_token", "")
        if tok == "bad-token":
            raise RuntimeError("401 Unauthorized")
        return _FakeVMSess(url, tok)

    from fastcua import session as sess_mod
    monkeypatch.setattr(sess_mod.BackgroundSession, "start_from_options", staticmethod(lambda *args, **kw: _fake_create_bg(**kw)))

    s1 = a.start_session(
        backend="vm",
        vm_url=vm_u,
        vm_token="good-token",
        vm_allow_insecure_http=True,
    )
    assert s1.backend == "vm"
    assert a._session_matches(s1, backend="auto", task="点击确定", vm_url=None, vm_token=None)[0] is True
    assert a._session_matches(s1, backend="vm", vm_url=vm_u, vm_token="bad-token", vm_allow_insecure_http=True)[0] is False

    # Mismatched vm_allow_insecure_http=False with auto/desktop must fail closed without closing s1
    with pytest.raises(RuntimeError, match="refusing to close background session"):
        a.start_session(backend="auto", task="点击确定", vm_allow_insecure_http=False)
    assert s1.closed is False
    assert a.bg_session is s1
    assert host_caps["n"] == 0

    # Re-auth with bad token closes old session and raises without falling back to desktop
    with pytest.raises(RuntimeError, match="401"):
        a.start_session(
            backend="vm",
            vm_url=vm_u,
            vm_token="bad-token",
            vm_allow_insecure_http=True,
        )
    assert s1.closed is True
    assert host_caps["n"] == 0
    assert a.bg_session is None


# =====================================================================
# Item 03 (P0) & Item 12 (P2): MCP bounded serial queue, cancel on stop/takeover,
# persistent single worker (0 leaked threads), drop pending writes on EOF
# =====================================================================

def test_r4_03_and_12_mcp_queue_cancel_and_single_persistent_worker(monkeypatch, tmp_path):
    from fastcua import mcp_server
    from fastcua.agent import Agent
    from fastcua.config import Config

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    a = Agent(cfg, verbose=False)

    job_a_started = threading.Event()
    release_job_a = threading.Event()
    executed: list[str] = []

    def _fake_call_tool(name: str, args: dict, ag: Agent, c: Config):
        executed.append(name)
        if name == "fastcua_observe":
            job_a_started.set()
            release_job_a.wait(timeout=3.0)
            return ("observed", False, None)
        if name == "fastcua_act":
            return ("acted", False, None)
        if name == "fastcua_session" and args.get("action") == "stop":
            ag.close_session()
            return ("stopped", False, None)
        return ("ok", False, None)

    monkeypatch.setattr(mcp_server, "_call_tool", _fake_call_tool)

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "fastcua_observe", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "fastcua_act", "arguments": {"steps": "[]"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "fastcua_session", "arguments": {"action": "stop"}}},
    ]

    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out_buf = io.BytesIO()

    def _writer():
        with os.fdopen(w_fd, "wb", buffering=0) as w:
            for req in reqs[:2]:
                w.write((json.dumps(req) + "\n").encode("utf-8"))
            assert job_a_started.wait(timeout=3.0)
            time.sleep(0.05)
            w.write((json.dumps(reqs[2]) + "\n").encode("utf-8"))
            time.sleep(0.1)
            release_job_a.set()
            time.sleep(0.15)

    before_threads = {t.name for t in threading.enumerate() if t.name.startswith("fc-mcp-")}
    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()
    mcp_server.serve(in_s=in_stream, out_s=out_buf, agent=a)
    wt.join(timeout=3.0)
    in_stream.close()

    assert "fastcua_act" not in executed
    responses = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses if "id" in r}
    assert by_id[2]["result"]["isError"] is True
    txt2 = by_id[2]["result"]["content"][0]["text"].lower()
    assert "abort" in txt2 or "cancel" in txt2 or "stopped" in txt2

    time.sleep(0.1)
    after_threads = {t.name for t in threading.enumerate() if t.name.startswith("fc-mcp-")}
    assert after_threads == before_threads


def test_r4_12_mcp_many_sequential_calls_single_worker_no_thread_leak(monkeypatch, tmp_path):
    from fastcua import mcp_server
    from fastcua.agent import Agent
    from fastcua.config import Config

    cfg = Config()
    cfg.home = tmp_path
    a = Agent(cfg, verbose=False)

    worker_tids: set[int] = set()

    def _fake_call_tool(name: str, args: dict, ag: Agent, c: Config):
        worker_tids.add(threading.get_ident())
        return (f"ok:{args.get('i')}", False, None)

    monkeypatch.setattr(mcp_server, "_call_tool", _fake_call_tool)

    lines = [
        json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "fastcua_observe", "arguments": {"i": i}}})
        for i in range(1, 26)
    ]
    in_stream = io.BytesIO(("\n".join(lines) + "\n").encode("utf-8"))
    out_buf = io.BytesIO()
    mcp_server.serve(in_s=in_stream, out_s=out_buf, agent=a)

    assert len(worker_tids) == 1
    responses = [json.loads(l) for l in out_buf.getvalue().decode("utf-8").splitlines() if l.strip()]
    assert len(responses) == 25


# =====================================================================
# Item 04 (P0): No replay on CDP write failure / VM 200 bad JSON / static-frame click
# =====================================================================

def test_r4_04_no_replay_on_cdp_vm_uncertain_writes_or_static_frame_click(monkeypatch, tmp_path):
    import fastcua.agent as agent_mod
    from fastcua import cdp_live, vm_backend
    from fastcua.config import Config

    cdp_writes = {"mousePressed": 0, "mouseReleased": 0}

    class _FakePersistentCDP:
        def __init__(self):
            self.reconnects = 0

        def call(self, method: str, params: dict | None = None, timeout_s: float = 10.0, **kw):
            if method == "Input.dispatchMouseEvent":
                ev = (params or {}).get("type", "")
                if ev in cdp_writes:
                    cdp_writes[ev] += 1
                if ev == "mouseReleased":
                    raise TimeoutError("socket read timeout after send")
            return {}

        def reconnect(self):
            self.reconnects += 1

    fp = _FakePersistentCDP()
    cin = cdp_live.CDPInput(fp, show_cursor=False)
    with pytest.raises(RuntimeError):
        cin.click(100.0, 200.0)
    assert cdp_writes["mousePressed"] == 1
    assert cdp_writes["mouseReleased"] == 1
    assert fp.reconnects == 0

    vm_posts = {"n": 0}

    class _BadBodyResp:
        status_code = 200
        def raise_for_status(self):
            return None
        def json(self):
            raise json.JSONDecodeError("truncated", '{"ok": tru', 10)

    class _BadBodyClient:
        def post(self, path, json=None):
            vm_posts["n"] += 1
            return _BadBodyResp()

    vcli = vm_backend.VMClientBackend(_u("http", "127.0.0.1:9999"), token="tok", allow_insecure_http=True)
    vcli._client = _BadBodyClient()
    with pytest.raises(RuntimeError):
        vcli._post_act({"op": "click", "x": 10, "y": 20})
    assert vm_posts["n"] == 1

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    cfg.change_timeout_s = 0.05
    cfg.settle_ms = 20

    f_static = _mkframe(400, 300, val=100)
    info = {"pid": 1, "app": "App", "bundle": "b", "window_title": "W"}
    import fastcua.grounding as grounding_mod
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (Rect(0, 0, 400, 300), dict(info)))
    monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1000, 1000))
    monkeypatch.setattr(agent_mod, "capture", lambda region=None: f_static)
    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: (f_static, dict(info)))
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False
    clicks = {"n": 0}
    a.input.click = lambda *args, **kw: clicks.__setitem__("n", clicks["n"] + 1)

    res = a.execute(Step.from_dict({"action": "click", "xy": [50, 50], "expect": {"type": "changes"}}), prefetch_next=False)
    assert res.ok is False
    assert clicks["n"] == 1


# =====================================================================
# Item 05 (P0): Strict RIL closing & numeric validation + partial_streamed
# =====================================================================

def test_r4_05_ril_strict_closing_numbers_and_partial_streamed():
    from fastcua.ril import RILStreamParser, RILTypeDelta

    for raw in ("«click!500,500", "«done!", "<<click!100,200", "<<done!"):
        p = RILStreamParser()
        acts = list(p.feed(raw)) + list(p.finish())
        assert len(acts) == 1 and acts[0].op == "invalid", f"raw={raw} -> {acts}"

    for raw in ("«click!100,bad,200»", "«click!500px,300»", "«drag!10,20,30»", "«scroll!500,500,abc»"):
        p = RILStreamParser()
        acts = list(p.feed(raw)) + list(p.finish())
        assert len(acts) == 1 and acts[0].op == "invalid", f"raw={raw} -> {acts}"

    p = RILStreamParser()
    out = []
    for chunk in ("«cli", "ck!50", "0,250", "»"):
        out.extend(p.feed(chunk))
    out.extend(p.finish())
    assert len(out) == 1 and out[0].op == "click" and out[0].coords == (500, 250)

    p2 = RILStreamParser()
    streamed_chars: list[str] = []
    out2 = []
    for chunk in ('«type!"hel', "lo"):
        for act in p2.feed(chunk):
            if isinstance(act, RILTypeDelta):
                streamed_chars.append(act.text)
            else:
                out2.append(act)
    out2.extend(p2.finish())
    assert "".join(streamed_chars) == "hello"
    assert len(out2) == 1 and out2[0].op == "invalid" and out2[0].streamed is True


# =====================================================================
# Item 06 (P0): Search vs VM/browser/PID routing disambiguation
# =====================================================================

def test_r4_06_routing_search_vm_browser_pid_disambiguation():
    from fastcua.realtime import auto_select_backend

    vm_u = _u("http", "127.0.0.1:9911")
    r1 = auto_select_backend("Search logs inside my Windows 11 (ARM) VM", default_vm_url=vm_u)
    assert r1.backend == "vm"

    r2 = auto_select_backend("Search on Google for logs inside my VM", default_vm_url=vm_u)
    assert r2.backend == "vm"

    r3 = auto_select_backend("在虚拟机里打开浏览器搜索天气", default_vm_url=vm_u)
    assert r3.backend == "vm"

    r4 = auto_select_backend("用必应来搜索微信教程")
    assert r4.backend == "cdp"

    r5 = auto_select_backend("用 Google 搜索 VM 教程", default_vm_url=vm_u)
    assert r5.backend == "cdp"

    r6 = auto_select_backend("在浏览器搜索如何在虚拟机里安装软件", default_vm_url=vm_u)
    assert r6.backend == "cdp"

    r7 = auto_select_backend("在微信里输入文本")
    assert r7.backend == "pid"

    with pytest.raises(ValueError, match="vm_url|虚拟机|VM"):
        auto_select_backend("Search logs inside my Windows 11 (ARM) VM")


# =====================================================================
# Item 07 (P0): Shared browser target ID pinning (reset / new task / closed tab)
# =====================================================================

def test_r4_07_cdp_target_id_pinning_reset_new_tab_and_closed_tab(monkeypatch):
    from fastcua import cdp_live

    u_work = _u("http", "127.0.0.1:8080", "/work")
    u_other = _u("http", "127.0.0.1:8080", "/other")
    ws_a = _u("ws", "127.0.0.1:9222", "/a")
    ws_b = _u("ws", "127.0.0.1:9222", "/b")

    tabs = [
        {"id": "tab-A", "type": "page", "url": u_work, "webSocketDebuggerUrl": ws_a},
        {"id": "tab-B", "type": "page", "url": u_other, "webSocketDebuggerUrl": ws_b},
    ]
    monkeypatch.setattr(cdp_live, "discover_tabs", lambda port=9222, timeout_s=1.0: (9222, list(tabs)))

    nav_calls: list[tuple[str, str]] = []

    class _FakeWS:
        def __init__(self, tid: str):
            self.tid = tid
            self.ws_url = ws_a
            self.closed = False

        def call(self, method: str, params: dict | None = None, timeout_s: float = 10.0, **kw):
            if method == "Page.navigate":
                nav_calls.append((self.tid, (params or {}).get("url", "")))
                return {"frameId": "f1", "loaderId": "L2"}
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "f1", "loaderId": "L2", "url": u_work}}}
            if method == "Runtime.evaluate":
                return {"result": {"value": json.dumps({"rs": "complete", "href": u_work, "tok": ""})}}
            return {}

        def close(self):
            self.closed = True

    b = object.__new__(cdp_live.CDPLiveSession)
    b.port = 9222
    b.url = u_work
    b.target_id = "tab-A"
    b._active_target_id = "tab-A"
    b._created_target_id = "tab-A"
    b._ws_url = ws_a
    b._active_ws_url = ws_a
    b._last_tab_sync_ts = 0.0
    b.show_cursor = False
    b._cdp = _FakeWS("tab-A")
    b._current_url = u_work
    b._proc = None
    b._owns_browser = False
    b._browser_pid = None
    b._closed = False
    b._profile_dir = None
    b._target_lock = threading.RLock()

    tabs[0], tabs[1] = tabs[1], tabs[0]
    assert b.is_alive() is True
    assert b.sync_active_target(allow_tab_switch=False) is False
    assert b.target_id == "tab-A"

    b.navigate(u_work, timeout_s=0.5)
    assert nav_calls == [("tab-A", u_work)]

    tabs[:] = [t for t in tabs if t["id"] != "tab-A"]
    assert b.is_alive() is False
    assert b.sync_active_target(allow_tab_switch=False) is False
    assert b.target_id == "tab-A"


# =====================================================================
# Item 08 (P1): VMBridgeServer concurrent same-ID dedup + 409 payload conflict
# =====================================================================

def test_r4_08_vm_bridge_concurrent_dedup_and_409_conflict():
    from fastcua.vm_backend import VMBridgeServer

    exec_count = {"n": 0}
    in_exec = threading.Event()
    release_exec = threading.Event()

    class _FakeInp:
        def click(self, *args, **kw):
            exec_count["n"] += 1
            in_exec.set()
            release_exec.wait(timeout=3.0)

    srv = VMBridgeServer(
        token="secret",
        capture_fn=lambda: _mkframe(),
        inp=_FakeInp(),
    )

    headers = {"Authorization": "Bearer secret"}
    results: list[tuple[int, dict]] = []

    def _call(payload: dict):
        code, _hdrs, raw = srv.handle_post("/act", json.dumps(payload).encode("utf-8"), headers=headers)
        results.append((code, json.loads(raw.decode("utf-8"))))

    p1 = {"action_id": "act-1", "op": "click", "x": 10, "y": 20}
    t1 = threading.Thread(target=_call, args=(p1,))
    t2 = threading.Thread(target=_call, args=(p1,))
    t1.start()
    assert in_exec.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    release_exec.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert exec_count["n"] == 1
    assert len(results) == 2
    assert all(code == 200 and body["ok"] is True for code, body in results)

    code_conflict, _, _ = srv.handle_post(
        "/act",
        json.dumps({"action_id": "act-1", "op": "click", "x": 99, "y": 88}).encode("utf-8"),
        headers=headers,
    )
    assert code_conflict == 409
    assert exec_count["n"] == 1


# =====================================================================
# Item 09 (P1): CDP navigate() loaderId/hash commit + initial/reused capture fail-closed
# =====================================================================

def test_r4_09_cdp_navigate_commit_and_capture_fail_closed(monkeypatch, tmp_path):
    import fastcua.agent as agent_mod
    from fastcua import cdp_live, session as sess_mod
    from fastcua.config import Config

    u_root = _u("http", "127.0.0.1:8080", "/#/")
    u_active = _u("http", "127.0.0.1:8080", "/#/active")
    u_base = _u("http", "127.0.0.1:8080", "/")

    class _HashWS:
        def call(self, method: str, params: dict | None = None, timeout_s: float = 10.0, **kw):
            if method == "Page.getFrameTree":
                return {"frameTree": {"frame": {"id": "f1", "loaderId": "L1", "url": u_root}}}
            if method == "Page.navigate":
                return {"frameId": "f1"}
            if method == "Runtime.evaluate":
                return {"result": {"value": json.dumps({"rs": "complete", "href": u_active, "tok": ""})}}
            return {}

    b = object.__new__(cdp_live.CDPLiveSession)
    b.port = 9222
    b.url = u_root
    b.target_id = "tab-H"
    b._active_target_id = "tab-H"
    b._created_target_id = "tab-H"
    b._active_ws_url = None
    b._last_tab_sync_ts = 0.0
    b.show_cursor = False
    b._owns_browser = False
    b._browser_pid = None
    b._proc = None
    b._closed = False
    b._target_lock = threading.RLock()
    b._cdp = _HashWS()
    b.navigate(u_active, timeout_s=0.5)
    assert b.url == u_active

    assert cdp_live.normalize_page_url(u_root) == u_root
    assert cdp_live.normalize_page_url(u_root) != u_base
    assert cdp_live.normalize_page_url(u_active) == u_active

    class _BrokenCDPSession:
        def start(self):
            return self
        def capture(self):
            raise RuntimeError("CDP capture failed")
        def close(self, **kw):
            pass

    monkeypatch.setattr(cdp_live, "CDPLiveSession", lambda **kw: _BrokenCDPSession())
    with pytest.raises(RuntimeError, match="CDP capture failed"):
        sess_mod.BackgroundSession.start_from_options(Config(), backend="cdp", url=u_base, preview=False)

    cfg = Config()
    cfg.home = tmp_path
    a = agent_mod.Agent(cfg, verbose=False)

    class _FlakySess:
        backend = "cdp"
        backend_name = "cdp"
        backend_obj = None
        session_id = "cdp-1"
        url = u_base
        browser = "chrome"
        cdp_port = 9222
        headless = False
        hide_window = True
        virtual_display = False
        app = None
        app_name = ""
        vm_url = None
        vm_name = None
        vm_token = None
        vm_allow_insecure_http = False
        def is_alive(self): return True
        def capture(self): raise RuntimeError("reused capture dead")
        def close(self, **kw): pass

    a.bg_session = _FlakySess()
    with pytest.raises(RuntimeError, match="reused capture dead"):
        a.start_session(backend="cdp", url=u_base, cdp_port=9222)


# =====================================================================
# Item 10 (P1): _resuming/_resume_gen takeover race + error propagation
# =====================================================================

def test_r4_10_resume_takeover_race_and_error_propagation(tmp_path):
    from fastcua.config import Config
    from fastcua.session import BackgroundSession

    in_capture = threading.Event()
    release_capture = threading.Event()
    cap_mode = {"fail": False}

    class _SlowBackend:
        name = "cdp"
        def capture(self):
            in_capture.set()
            release_capture.wait(timeout=3.0)
            if cap_mode["fail"]:
                raise RuntimeError("capture failed on resume")
            return (_mkframe(), {})
        def show_for_takeover(self):
            return True
        def hide_for_background(self):
            return True
        def close(self, **kw):
            pass

    cfg = Config()
    cfg.home = tmp_path
    sess = BackgroundSession(backend="cdp", backend_obj=_SlowBackend(), cfg=cfg, preview=None)
    sess.takeover()
    rev_before = sess.takeover_rev
    assert sess.paused is True

    rt = threading.Thread(target=sess.resume)
    rt.start()
    assert in_capture.wait(timeout=2.0)
    sess.takeover()
    assert sess.takeover_rev > rev_before
    release_capture.set()
    rt.join(timeout=3.0)

    assert sess.paused is True

    in_capture.clear()
    release_capture.set()
    cap_mode["fail"] = True
    with pytest.raises(RuntimeError, match="capture failed on resume"):
        sess.resume()
    assert sess.paused is True


# =====================================================================
# Item 11 (P1): PID exact app match + window_id pinning
# =====================================================================

def test_r4_11_pid_exact_app_match_and_window_id_pinning(monkeypatch):
    from fastcua import bg_macos

    class _FakeRA:
        def __init__(self, pid: int, name: str, bundle: str):
            self._pid, self._name, self._bundle = pid, name, bundle
        def processIdentifier(self): return self._pid
        def localizedName(self): return self._name
        def bundleIdentifier(self): return self._bundle
        def executableURL(self): return None
        def activationPolicy(self): return 0

    fake_apps = [
        _FakeRA(101, "WeChat Helper", "com.tencent.xinWeChat.helper"),
        _FakeRA(102, "Notes", "com.apple.Notes"),
        _FakeRA(103, "Notes", "com.apple.Notes"),
        _FakeRA(104, "Safari", "com.apple.Safari"),
    ]

    with mock.patch("AppKit.NSWorkspace") as m_ws:
        m_ws.sharedWorkspace.return_value.runningApplications.return_value = fake_apps
        with pytest.raises(RuntimeError):
            bg_macos.resolve_app_pid("WeChat", launch=False, timeout_s=0.05)
        assert bg_macos.resolve_app_pid("Safari" + ".app", launch=False) == 104
        with pytest.raises(ValueError, match="[Aa]mbiguous|multiple|多个"):
            bg_macos.resolve_app_pid("Notes", launch=False)

    import types
    my_pid = os.getpid()
    wins = [types.SimpleNamespace(window_id=5001, pid=my_pid, owner="Safari", app="Safari", title="Main", bounds=Rect(0, 0, 800, 600))]
    monkeypatch.setattr(bg_macos, "resolve_app_pid", lambda name, **kw: my_pid)
    monkeypatch.setattr(bg_macos, "window_info_for_pid", lambda pid, **kw: wins[0] if wins else None)
    monkeypatch.setattr(bg_macos, "window_info_by_id", lambda pid, wid: wins[0] if wins and wins[0].window_id == wid else None)
    monkeypatch.setattr(bg_macos, "capture_window_by_id", lambda wid, bounds=None: _mkframe(800, 600))

    pb = bg_macos.PidBackend(app_name="Safari", launch=False)
    pb.start()
    assert pb.window_id == 5001
    assert pb.is_alive() is True
    frame, meta = pb.capture()
    assert frame.width == 800 and meta["window_id"] == 5001

    wins[:] = [types.SimpleNamespace(window_id=5002, pid=my_pid, owner="Safari", app="Safari", title="Other", bounds=Rect(0, 0, 800, 600))]
    assert pb.is_alive() is False
    with pytest.raises(RuntimeError):
        pb.capture()
    with pytest.raises(RuntimeError):
        pb._verify_bound_window()
