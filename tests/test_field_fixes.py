"""Regression tests for the 12 field-report fixes (speed, reliability, correctness)."""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from fastcua import ax, capture, cdp, cli, ocr, safety, scripting
from fastcua.agent import Agent
from fastcua.cdp_live import CDPLiveSession
from fastcua.config import Config
from fastcua.geometry import Frame, Rect
from fastcua.grounding import Hit
from fastcua.plan import Step


def _blank_frame(w: int = 120, h: int = 80, val: int = 240) -> Frame:
    return Frame(np.full((h, w, 3), val, np.uint8), 0.0, 0.0, 1.0)


def _make_fake_pid_session(pid: int = 4321, app_name: str = "Calculator"):
    fake_input = SimpleNamespace(
        click=mock.MagicMock(),
        hotkey=mock.MagicMock(),
        type_text=mock.MagicMock(return_value="typed"),
        move=mock.MagicMock(),
        drag=mock.MagicMock(),
        scroll=mock.MagicMock(),
    )
    sess = SimpleNamespace(
        backend="pid",
        app=app_name,
        url=None,
        headless=False,
        cdp_port=None,
        virtual_display=False,
        vm_url=None,
        vm_name=None,
        paused=False,
        user_intervened=False,
        stopped_by_user=False,
        takeover_rev=0,
        input=fake_input,
        backend_obj=SimpleNamespace(pid=pid, image_unavailable=False),
        is_alive=lambda: True,
        capture=lambda: (_blank_frame(), {"backend": "pid", "app": app_name, "pid": pid}),
        ax_nodes=lambda: [],
        page_text=lambda: "",
        push_preview=mock.MagicMock(),
        consume_user_intervened=lambda: False,
        wait_until_resumed=lambda: True,
        close=mock.MagicMock(),
    )
    return sess


# ------------------------------------------------------------------ Fix #1: PID AXPress click
def test_pid_backend_click_uses_ax_press():
    ag = Agent(Config(), verbose=False)
    sess = _make_fake_pid_session(pid=4321, app_name="Calculator")
    ag.bg_session = sess
    node = ax.AXNode(
        element=object(),
        role="AXButton",
        title="7",
        desc="",
        value="",
        ident="",
        rect=Rect(10, 10, 40, 40),
        depth=1,
        actions=("AXPress",),
    )
    hit = Hit(30.0, 30.0, "ax", 1.0, node=node)
    perc = SimpleNamespace(info={"bundle": "com.apple.calculator"}, screen_rect=Rect(0, 0, 200, 200))

    with mock.patch.object(ax, "actions_of", return_value=["AXPress"]), \
         mock.patch.object(ax, "press", return_value=True) as mock_press:
        method, _ = ag._act(Step("click", label="7"), hit, perc, pinned_sess=sess, start_rev=0)

    assert method == "ax-press"
    mock_press.assert_called_once_with(node)
    sess.input.click.assert_not_called()


# ------------------------------------------------------------------ Fix #2: PID hotkey & type(replace=True)
def test_pid_backend_hotkey_uses_ax_menu_shortcut():
    ag = Agent(Config(), verbose=False)
    sess = _make_fake_pid_session(pid=5555, app_name="TextEdit")
    ag.bg_session = sess
    perc = SimpleNamespace(info={"bundle": "com.apple.TextEdit"}, screen_rect=Rect(0, 0, 400, 300))

    with mock.patch.object(ax, "press_menu_shortcut", return_value=True) as mock_menu:
        method, _ = ag._act(Step("hotkey", keys=("cmd", "s")), None, perc, pinned_sess=sess, start_rev=0)

    assert method == "ax-menu-hotkey"
    mock_menu.assert_called_once_with(5555, ("cmd", "s"))
    sess.input.hotkey.assert_not_called()


def test_pid_backend_type_replace_uses_ax_value_and_menu_select_all():
    ag = Agent(Config(), verbose=False)
    sess = _make_fake_pid_session(pid=5555, app_name="TextEdit")
    ag.bg_session = sess
    node = ax.AXNode(
        element=object(),
        role="AXTextArea",
        title="Body",
        desc="",
        value="",
        ident="",
        rect=Rect(10, 10, 200, 100),
        depth=1,
        actions=(),
    )
    hit = Hit(50.0, 50.0, "ax", 1.0, node=node)
    perc = SimpleNamespace(info={"bundle": "com.apple.TextEdit"}, screen_rect=Rect(0, 0, 400, 300))

    with mock.patch.object(ax, "set_value", return_value=True) as mock_set, \
         mock.patch.object(ax, "get_value_str", return_value="hello"), \
         mock.patch.object(ax, "focus", return_value=True):
        method, _ = ag._act(Step("type", label="Body", text="hello", replace=True), hit, perc, pinned_sess=sess, start_rev=0)

    assert method == "ax-value"
    mock_set.assert_called_once_with(node, "hello")
    sess.input.hotkey.assert_not_called()

    # Without hit, replace=True should use press_menu_shortcut(pid, ("cmd", "a")) instead of global hotkey
    with mock.patch.object(ax, "press_menu_shortcut", return_value=True) as mock_menu:
        method2, _ = ag._act(Step("type", text="world", replace=True), None, perc, pinned_sess=sess, start_rev=0)

    assert method2 == "type-typed"
    mock_menu.assert_called_once_with(5555, ("cmd", "a"))
    sess.input.hotkey.assert_not_called()


def test_press_menu_shortcut_matches_ax_menu_bar():
    fake_item = object()
    fake_menu = object()
    fake_bar = object()
    fake_app = object()

    attrs = {
        (fake_app, "AXMenuBar"): fake_bar,
        (fake_bar, "AXChildren"): [fake_menu],
        (fake_menu, "AXChildren"): [fake_item],
        (fake_item, "AXMenuItemCmdChar"): "S",
        (fake_item, "AXMenuItemCmdModifiers"): 0,
        (fake_item, "AXEnabled"): True,
    }

    def fake_attr(el, name):
        return attrs.get((el, name))

    with mock.patch.object(ax, "is_trusted", return_value=True), \
         mock.patch.object(ax, "app_element", return_value=fake_app), \
         mock.patch.object(ax, "_attr", side_effect=fake_attr), \
         mock.patch("ApplicationServices.AXUIElementPerformAction", return_value=0) as mock_perform, \
         mock.patch("ApplicationServices.AXUIElementSetMessagingTimeout", return_value=0):
        ok = ax.press_menu_shortcut(1234, ("cmd", "s"))

    assert ok is True
    mock_perform.assert_called_once_with(fake_item, "AXPress")


# ------------------------------------------------------------------ Fix #3: Stale frontmost_window cache
def test_frontmost_window_prefers_live_ax_focused_pid():
    stale_app = SimpleNamespace(
        processIdentifier=lambda: 100,
        localizedName=lambda: "Terminal",
        bundleIdentifier=lambda: "com.apple.Terminal",
    )
    live_app = SimpleNamespace(
        processIdentifier=lambda: 200,
        localizedName=lambda: "Calculator",
        bundleIdentifier=lambda: "com.apple.calculator",
    )
    fake_appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=lambda: stale_app)),
        NSRunningApplication=SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda pid: live_app if pid == 200 else stale_app),
    )
    fake_as = SimpleNamespace(
        AXIsProcessTrusted=lambda: True,
        AXUIElementCreateSystemWide=lambda: object(),
        AXUIElementSetMessagingTimeout=lambda el, t: 0,
        AXUIElementCopyAttributeValue=lambda el, attr, ref: (0, object()),
        AXUIElementGetPid=lambda el, ref: (0, 200),
    )
    fake_wins = [
        {
            "kCGWindowOwnerPID": 200,
            "kCGWindowLayer": 0,
            "kCGWindowName": "Calculator",
            "kCGWindowBounds": {"X": 50, "Y": 60, "Width": 300, "Height": 400},
        },
        {
            "kCGWindowOwnerPID": 100,
            "kCGWindowLayer": 0,
            "kCGWindowName": "bash",
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 800, "Height": 600},
        },
    ]

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda opts, wid: fake_wins,
    )

    with mock.patch.dict(sys.modules, {"AppKit": fake_appkit, "ApplicationServices": fake_as, "Quartz": fake_quartz}):
        rect, info = capture.frontmost_window()

    assert info["pid"] == 200
    assert info["app"] == "Calculator"
    assert info["bundle"] == "com.apple.calculator"
    assert rect == Rect(50, 60, 300, 400)


# ------------------------------------------------------------------ Fix #4: doctor hang guard & AX timeout
def test_bench_respects_max_total_s():
    calls = 0

    def slow_fn():
        nonlocal calls
        calls += 1
        time.sleep(0.06)

    ms = cli._bench(slow_fn, n=20, max_total_s=0.1)
    assert calls < 10
    assert len(ms) == calls


# ------------------------------------------------------------------ Fix #5: Active CDP run S0 skip message
def test_run_with_active_cdp_and_no_model_explains_s0_skip():
    ag = Agent(Config(), verbose=False)
    ag.planner.ep.model = ""
    fake_cdp = SimpleNamespace(
        backend="cdp",
        app=None,
        url="about:blank",
        paused=False,
        user_intervened=False,
        stopped_by_user=False,
        takeover_rev=0,
        is_alive=lambda: True,
        capture=lambda: (_blank_frame(), {"backend": "cdp", "bundle": "fastcua.cdp", "window_title": "Test"}),
        ax_nodes=lambda: [],
        page_text=lambda: "",
        push_preview=mock.MagicMock(),
        consume_user_intervened=lambda: False,
        wait_until_resumed=lambda: True,
        close=mock.MagicMock(),
    )
    ag.bg_session = fake_cdp

    with mock.patch.object(ag.safety, "start_hotkey", return_value=False), \
         mock.patch.object(ag.safety, "stop"), \
         mock.patch.object(ag.skills, "find_match", return_value=(None, {}, 0.0)):
        with pytest.raises(RuntimeError, match="skips host S0 auto-script"):
            ag.run("音量调到50")


# ------------------------------------------------------------------ Fix #6: CDP session start --url reloads same URL
def test_start_session_default_to_cdp_reloads_same_url():
    ag = Agent(Config(), verbose=False)
    test_url = "http://" + "127.0.0.1:8765/page"
    fake_cdp = SimpleNamespace(
        backend="cdp",
        app=None,
        url=test_url,
        headless=True,
        cdp_port=None,
        virtual_display=False,
        vm_url=None,
        vm_name=None,
        preview_requested=False,
        preview=None,
        paused=False,
        user_intervened=False,
        stopped_by_user=False,
        takeover_rev=0,
        step_count=0,
        backend_obj=SimpleNamespace(url=test_url),
        is_alive=lambda: True,
        navigate=mock.MagicMock(),
        capture=lambda: (_blank_frame(), {"backend": "cdp"}),
        push_preview=mock.MagicMock(),
        ensure_preview=mock.MagicMock(),
        close=mock.MagicMock(),
    )
    ag.bg_session = fake_cdp

    # Explicit `session start --url <same_url>` (default_to_cdp=True) forces reload
    ag.start_session(backend="cdp", url=test_url, headless=True, default_to_cdp=True)
    fake_cdp.navigate.assert_called_once_with(test_url, force_reload=True)

    # Implicit reuse (default_to_cdp=False, reset=False) does NOT force reload
    fake_cdp.navigate.reset_mock()
    ag.start_session(backend="cdp", url=test_url, headless=True, default_to_cdp=False)
    fake_cdp.navigate.assert_not_called()


# ------------------------------------------------------------------ Fix #7: Safety gate precision
def test_safety_allows_benign_submit_and_blocks_high_risk():
    assert safety.looks_dangerous("提交画布") is False
    assert safety.looks_dangerous("Submit Canvas") is False
    assert safety.looks_dangerous("提交表单草稿") is False
    assert safety.looks_dangerous("提交订单") is True
    assert safety.looks_dangerous("提交支付") is True
    assert safety.looks_dangerous("Submit Payment") is True
    assert safety.looks_dangerous("确认支付") is True
    assert safety.looks_dangerous("Delete Account") is True


# ------------------------------------------------------------------ Fix #8: CDP port error message
def test_cdp_tabs_error_reports_requested_port():
    with mock.patch.object(cdp, "discover_tabs", return_value=(None, [])):
        ok, msg = cdp.run_cdp("tabs", port=9999)
    assert ok is False
    assert "127.0.0.1:9999" in msg
    assert "--remote-debugging-port=9999" in msg
    assert "9222/9229" not in msg


# ------------------------------------------------------------------ Fix #9: CDPLiveSession is_alive transient retry
def test_cdp_live_is_alive_retries_once_on_transient_failure():
    s = CDPLiveSession(url="about:blank", port=9222)
    s._cdp = object()
    s.port = 9222
    s._active_target_id = "tid-1"
    live_tab = {"id": "tid-1", "url": "about:blank", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/page/1"}
    other_tab = {"id": "other", "url": "about:blank", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/page/2"}

    with mock.patch("fastcua.cdp_live.discover_tabs", side_effect=[(None, []), (9222, [live_tab])]) as mock_disc, \
         mock.patch("fastcua.cdp_live.time.sleep"):
        assert s.is_alive() is True
    assert mock_disc.call_count == 2

    # When Chrome responds with a tab list missing pinned_tid, fail immediately without retry
    with mock.patch("fastcua.cdp_live.discover_tabs", return_value=(9222, [other_tab])) as mock_disc2, \
         mock.patch("fastcua.cdp_live.time.sleep") as mock_sleep:
        assert s.is_alive() is False
    assert mock_disc2.call_count == 1
    mock_sleep.assert_not_called()


# ------------------------------------------------------------------ Fix #10: CLI daemon routing & scriptability cache
def test_cli_daemon_routing_and_scriptability_cache():
    assert "probe" in cli._DAEMON_CMDS
    assert "cdp" in cli._DAEMON_CMDS
    assert "probe" not in cli._SESSION_SCOPED_CMDS

    scripting._SCRIPTABILITY_CACHE.clear()
    with mock.patch.object(scripting, "_find_app_bundle_path", return_value=None) as mock_find:
        c1 = scripting.probe_app_scriptability("DemoApp", "com.demo.test", 999)
        c2 = scripting.probe_app_scriptability("DemoApp", "com.demo.test", 999)
    assert c1 is c2
    assert mock_find.call_count == 1


# ------------------------------------------------------------------ Fix #11: _poll_for_text fast-fail on static mismatch
def test_poll_for_text_fast_fails_on_static_mismatch():
    ag = Agent(Config(), verbose=False)
    frame = _blank_frame()

    with mock.patch("fastcua.grounding.capture_active_window", return_value=(frame, {"app": "Test", "bundle": "com.test"})), \
         mock.patch.object(ax, "is_trusted", return_value=False), \
         mock.patch.object(ocr, "recognize", return_value=[]):
        t0 = time.monotonic()
        ok, _ = ag._poll_for_text("NEVER_APPEARS", True, 2.0, ax_on=False, explicit_timeout=False)
        dt = time.monotonic() - t0

    assert ok is False
    assert dt < 1.0


# ------------------------------------------------------------------ Fix #12: Chinese OCR 1-char CJK fuzzy fallback
def test_ocr_cjk_fuzzy_fallback_matches_single_char_misread():
    lines = [ocr.OCRLine(text="当前状态：忌处理", rect=Rect(10, 20, 120, 24), conf=0.9)]
    assert ocr.contains_text(lines, "待处理") is True
    hits = ocr.find("待处理", lines, _blank_frame())
    assert len(hits) == 1
    score, rect, txt = hits[0]
    assert txt == "当前状态：忌处理"
    assert rect == Rect(10, 20, 120, 24)
    assert 0.6 <= score <= 0.75

    # 2-char CJK should not fuzzy-match to avoid false positives
    assert ocr.contains_text([ocr.OCRLine(text="忌处", rect=Rect(0, 0, 40, 20), conf=0.9)], "待处") is False
