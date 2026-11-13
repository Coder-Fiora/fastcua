import numpy as np
import pytest

from fastcua.geometry import Frame, Rect
from fastcua.plan import Step, parse_plan
from fastcua.skills import fill, normalize_task, templatize
from fastcua.stability import thumb, wait_change_and_settle
from fastcua.vlm import parse_point


def mkframe(w=400, h=300, ox=100, oy=50, s=2.0, val=0):
    return Frame(np.full((h, w, 3), val, np.uint8), ox, oy, s)


# ---------------- geometry ----------------
def test_retina_mapping():
    f = mkframe(800, 600, ox=100, oy=50, s=2.0)  # 400x300 pt window at (100,50)
    assert f.to_screen(0, 0) == (100, 50)
    assert f.to_screen(800, 600) == (500, 350)
    assert f.from_screen(300, 200) == (400, 300)
    assert f.screen_rect == Rect(100, 50, 400, 300)


def test_negative_origin_secondary_display():
    f = mkframe(200, 100, ox=-1920, oy=-200, s=1.0)
    assert f.to_screen(50, 10) == (-1870, -190)


def test_crop_then_resize_keeps_mapping():
    f = mkframe(2000, 1000, ox=0, oy=0, s=2.0)
    c = f.crop_screen(Rect(100, 100, 400, 200))  # -> 800x400 px
    assert (c.width, c.height) == (800, 400)
    assert c.to_screen(0, 0) == (100, 100)
    r = c.resized(400)
    assert r.width == 400
    x, y = r.to_screen(200, 100)  # center of resized crop
    assert abs(x - 300) < 1e-6 and abs(y - 200) < 1e-6


def test_rel1000():
    f = mkframe(1000, 500, ox=10, oy=20, s=2.0)
    assert f.rel1000_to_screen(500, 500) == (10 + 250, 20 + 125)


# ---------------- grounding output parsing ----------------
@pytest.mark.parametrize("txt,exp", [
    ("512 300", (512, 300)),
    ("(512, 300)", (512, 300)),
    ("click(start_box='(120,45)')", (120, 45)),
    ('{"bbox_2d": [100, 200, 140, 240], "label": "ok"}', (120, 220)),
    ("NONE", None),
    ("", None),
])
def test_parse_point(txt, exp):
    assert parse_point(txt) == exp


# ---------------- plan parsing ----------------
def test_parse_plan_fenced_and_keys_string():
    raw = """```json
{"thought":"go","status":"done","steps":[
 {"action":"hotkey","keys":"cmd+l"},
 {"action":"type","label":"Search","text":"hi","expect":{"type":"text_appears","value":"hi"}},
 {"action":"teleport"}]}
```"""
    p = parse_plan(raw)
    assert p.status == "done"
    assert [s.action for s in p.steps] == ["hotkey", "type"]
    assert p.steps[0].keys == ["cmd", "l"]
    assert p.steps[1].needs_target


# ---------------- stability ----------------
def test_wait_detects_change_then_settle():
    frames = [mkframe(val=0)] * 3 + [mkframe(val=200)] * 20
    it = iter(frames)
    base = thumb(mkframe(val=0))
    wr = wait_change_and_settle(lambda: next(it), base, change_timeout_s=1, settle_ms=60, poll_ms=5)
    assert wr.changed and wr.settled


def test_wait_no_change_times_out_fast():
    base = thumb(mkframe(val=0))
    wr = wait_change_and_settle(lambda: mkframe(val=0), base, change_timeout_s=0.1, settle_ms=50, poll_ms=10)
    assert not wr.changed and wr.elapsed_ms < 400


def test_mask_ignores_clock_region():
    a = mkframe(val=0)
    b = mkframe(val=0)
    b.image[0:20, 0:40] = 255  # "clock" top-left in pixels -> screen (100,50) size 20x10pt
    mask = [Rect(100, 50, 20, 10)]
    from fastcua.stability import diff
    assert diff(thumb(a, mask), thumb(b, mask)) == 0
    assert diff(thumb(a), thumb(b)) > 2


def test_small_change_detected():
    from fastcua.stability import diff
    a = mkframe(1600, 1000, val=255)
    b = mkframe(1600, 1000, val=255)
    b.image[600:640, 80:220] = 0  # short status text on a large window
    assert diff(thumb(a), thumb(b)) > 2


# ---------------- skills templating ----------------
def test_params_templating_roundtrip():
    params = {"q": "天气预报"}
    assert normalize_task("在 Safari 搜索 天气预报", params) == "在 Safari 搜索 {q}"
    t = templatize("天气预报", params)
    assert t == "{q}" and fill(t, {"q": "股票"}) == "股票"


def test_safety_user_active_does_not_false_trigger_when_idle():
    from fastcua.safety import Safety
    s = Safety()
    s._seconds_since_hid_input = lambda: 2.0  # user idle 2s -> never block even when _last_inject == 0
    assert not s.user_active()
    s._seconds_since_hid_input = lambda: 0.1  # user moved 100ms ago, before any inject -> active
    assert s.user_active()
    s.note_inject()
    s._seconds_since_hid_input = lambda: 0.2  # 200ms ago, older than our inject (~0ms ago) -> ours
    assert not s.user_active()


def test_cli_client_imports_remain_stdlib_only():
    import subprocess, sys
    out = subprocess.check_output(
        [sys.executable, "-c", "import sys, fastcua.cli; print('cv2' in sys.modules, 'numpy' in sys.modules, 'Quartz' in sys.modules)"],
        text=True,
    ).strip()
    assert out == "False False False"


def test_step_xy_and_rel_grounding():
    from fastcua.config import Config
    from fastcua.grounding import Grounder, Perception

    # mkframe(w=800, h=600, ox=100, oy=50, s=2.0) -> screen_rect (100, 50, 400, 300)
    p = Perception(Config(), frame=mkframe(800, 600, ox=100, oy=50, s=2.0), info={})
    g = Grounder(Config())

    s_xy = Step.from_dict({"action": "click", "xy": [320, 210], "app": "WeChat"})
    assert s_xy.needs_target and s_xy.app == "WeChat"
    h_xy = g.locate(s_xy, p)
    assert h_xy is not None and (h_xy.x, h_xy.y, h_xy.source) == (320.0, 210.0, "xy")

    s_rel = Step.from_dict({"action": "type", "rel": [0.5, 0.2], "text": "你好"})
    assert s_rel.needs_target
    h_rel = g.locate(s_rel, p)
    assert h_rel is not None and (h_rel.x, h_rel.y, h_rel.source) == (300.0, 110.0, "rel")

    s_scroll = Step.from_dict({"action": "scroll", "xy": [200, 200], "scroll": -3})
    assert s_scroll.needs_target


def test_perception_has_text_checks_window_title_without_ocr():
    from fastcua.config import Config
    from fastcua.grounding import Perception

    p = Perception(Config(), frame=mkframe(200, 100), info={"window_title": "gpt - Google Search"})
    assert p.has_text("Google Search", allow_ocr=False)
    assert not p.has_text("Missing", allow_ocr=False)


def test_expect_none_skips_capture_and_wait_for_polls(monkeypatch, tmp_path):
    import fastcua.agent as agent_mod
    import fastcua.grounding as grounding_mod
    from fastcua.config import Config

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    cfg.ax_time_budget_s = 0.05

    renders = {"n": 0}
    f0 = mkframe(200, 100, ox=0, oy=0, s=1.0, val=0)

    def fake_cap(region=None):
        renders["n"] += 1
        return f0

    def fake_frontmost():
        title = "Loading..." if renders["n"] < 2 else "Target Ready"
        return Rect(0, 0, 200, 100), {"pid": 1, "app": "Fake", "bundle": "com.example.fake", "window_title": title}

    monkeypatch.setattr(agent_mod, "capture", fake_cap)
    monkeypatch.setattr(agent_mod, "frontmost_window", fake_frontmost)
    monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1000, 1000))
    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: fake_frontmost()[::-1] and (f0, fake_frontmost()[1]))
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False
    a.input.hotkey = lambda *keys: None
    a.input.type_unicode = lambda text, chunk=1: None

    # expect: none with prefetch_next=False must skip screen capture completely
    r1 = a.execute(Step.from_dict({"action": "hotkey", "keys": ["cmd", "l"], "expect": {"type": "none"}}), prefetch_next=False)
    r2 = a.execute(Step.from_dict({"action": "hotkey", "keys": ["cmd", "c"], "expect": {"type": "none"}}), prefetch_next=False)
    assert r1.ok and r2.ok
    assert renders["n"] == 0

    # wait_for polls window_title / frame until "Target Ready" appears
    def cap_active():
        renders["n"] += 1
        _, info = fake_frontmost()
        return f0, info

    monkeypatch.setattr(grounding_mod, "capture_active_window", cap_active)
    rw = a.execute(Step.from_dict({"action": "wait_for", "expect": {"type": "text_appears", "value": "Target Ready", "timeout_s": 1.0}}))
    assert rw.ok and renders["n"] >= 2


def test_cli_ocr_fast_flag():
    from fastcua.cli import _build_parser, _ocr_mode

    p = _build_parser()
    assert _ocr_mode(p.parse_args(["observe", "--ocr-fast"])) == "fast"
    assert _ocr_mode(p.parse_args(["act", "[]", "--ocr"])) == "always"
    assert _ocr_mode(p.parse_args(["act", "[]", "--no-ocr"])) == "never"
    assert _ocr_mode(p.parse_args(["act", "[]"])) == "auto"


def test_ax_find_prefers_and_filters_visible():
    from fastcua.ax import AXNode, find, summarize

    vis = Rect(0, 30, 1000, 700)
    offscreen_small = AXNode(None, "AXLink", "立即下载", "", "", "", Rect(400, 5200, 100, 30), 1)
    hero_visible = AXNode(None, "AXLink", "", "立即下载", "", "", Rect(800, 400, 260, 68), 1)
    edge_clipped = AXNode(None, "AXButton", "Next", "", "", "", Rect(950, 700, 100, 60), 1)

    hits = find("立即下载", [offscreen_small, hero_visible], role_hint="link", visible=vis)
    assert len(hits) == 1 and hits[0][1] is hero_visible

    # clipped visible item still found; completely offscreen hidden from summary
    assert len(find("Next", [edge_clipped], visible=vis)) == 1
    s = summarize([offscreen_small, hero_visible], clip=vis)
    assert s.splitlines() == ["Link:'立即下载'"]


def test_localized_animation_settles_early():
    # Continuous tiny <4% flicker in one corner after initial change settles ~450ms instead of 2s timeout
    base_f = mkframe(400, 300, ox=0, oy=0, s=1.0, val=0)
    idx = {"i": 0}

    def grab():
        idx["i"] += 1
        f = mkframe(400, 300, ox=0, oy=0, s=1.0, val=200)
        # tiny 12x12px ticker at top-left (~0.1% of frame -> <= 4% threshold) changing each frame
        f.image[0:12, 0:12] = (idx["i"] * 47) % 255
        return f

    wr = wait_change_and_settle(grab, thumb(base_f), change_timeout_s=0.5, settle_ms=100, poll_ms=15, max_total_s=2.0)
    assert wr.changed and wr.settled and wr.elapsed_ms < 1000


def test_open_app_already_frontmost_and_log_reset_after_run(monkeypatch, tmp_path):
    import fastcua.agent as agent_mod
    import fastcua.grounding as grounding_mod
    from fastcua.config import Config

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    f0 = mkframe(400, 300, ox=0, oy=0, s=1.0, val=0)
    info = {"pid": 1, "app": "Safari浏览器", "bundle": "com.apple.Safari", "window_title": "Test"}

    monkeypatch.setattr(agent_mod, "capture", lambda region=None: f0)
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (Rect(0, 0, 400, 300), dict(info)))
    monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1000, 1000))
    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: (f0, dict(info)))
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False
    a.safety.start_hotkey = lambda *_: False
    a.input.hotkey = lambda *keys: None

    # First run sets and closes self.log; must reset self.log to None afterward
    ok = a.run("smoke", steps=[Step.from_dict({"action": "hotkey", "keys": ["cmd", "l"], "expect": {"type": "none"}})])
    assert ok and a.log is None

    # Subsequent open_app without url when already frontmost hits open-app-noop without closed-log error
    r = a.execute(Step.from_dict({"action": "open_app", "text": "Safari"}), prefetch_next=False)
    assert r.ok and r.method == "open-app-noop"
