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
