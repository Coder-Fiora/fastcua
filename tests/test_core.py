import numpy as np
import pytest

from fastcua.geometry import Frame, Rect
from fastcua.plan import Step, parse_plan
from fastcua.skills import fill, normalize_task, templatize
from fastcua.stability import thumb, wait_change_and_settle
from fastcua.vlm import parse_point


def test_release_version(capsys):
    import tomllib
    from pathlib import Path
    import fastcua
    from fastcua import cli, mcp_server

    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    version = tomllib.loads(project.read_text("utf-8"))["project"]["version"]
    assert fastcua.__version__ == mcp_server.SERVER_INFO["version"] == version
    with pytest.raises(SystemExit) as result:
        cli.main(["--version"])
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == f"fastcua {version}"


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
    monkeypatch.setattr(grounding_mod.ocr, "recognize", lambda *a, **kw: [])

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


# ---------------- 5 visual optimizations ----------------
def test_parse_roi_and_jpeg_cache():
    from fastcua.geometry import parse_roi

    b = Rect(100, 50, 1000, 500)
    r1 = parse_roi("top_left", b)
    r2 = parse_roi("top-left", b)
    assert r1 == r2 == Rect(100, 50, 450, 225)
    r3 = parse_roi([0.5, 0.2, 1.2, 0.8], b)
    assert r3 is not None and (r3.x, r3.y, r3.w, r3.h) == pytest.approx((600.0, 150.0, 500.0, 300.0))
    assert parse_roi("invalid", b) is None

    f = mkframe(200, 100, val=128)
    b1 = f.encode_jpeg(80)
    b2 = f.encode_jpeg(80)
    assert b1 is b2


def test_som_candidates_filters_slivers_and_decorative_images():
    from fastcua.ax import AXNode, format_som, som_candidates, summarize

    vis = Rect(0, 0, 1000, 700)
    nodes = [
        AXNode(None, "AXImage", "", "", "", "FaviconImageView", Rect(20, 20, 16, 16), 2),
        AXNode(None, "AXButton", "", "", "", "", Rect(990, 50, 6, 420), 2),   # hairline sliver -> skip
        AXNode(None, "AXButton", "", "", "", "", Rect(40, 20, 16, 16), 2),    # unlabeled close icon #1
        AXNode(None, "AXButton", "", "", "", "", Rect(65, 20, 16, 16), 2),    # unlabeled min icon #2
        AXNode(None, "AXButton", "Save", "", "", "", Rect(800, 600, 80, 30), 2),
    ]
    txt = summarize(nodes, clip=vis)
    assert "FaviconImageView" not in txt and txt == "Button:'Save'"

    cands = som_candidates(nodes, clip=vis)
    assert len(cands) == 2
    formatted = format_som(cands, vis)
    assert "[#1] Button" in formatted and "[#2] Button" in formatted


def test_vlm_families_parse_point_and_annotate_som_non_mutating():
    from fastcua.vlm import annotate_som, detect_family, effective_coord_mode

    assert detect_family("ui-tars-1.5-7b") == "ui-tars"
    assert detect_family("Qwen/Qwen2.5-VL-7B-Instruct") == "qwen2.5-vl"
    assert detect_family("Qwen3-VL-8B") == "qwen3-vl"
    assert effective_coord_mode("auto", "qwen2.5-vl") == "abs"
    assert effective_coord_mode("auto", "ui-tars") == "rel1000"

    assert parse_point("Thought: step 1\nAction: click(start_box='<|box_start|>(420, 310)<|box_end|>')") == (420, 310)
    assert parse_point('{"point_2d": [320, 180]}') == (320, 180)
    assert parse_point("<point>111 222</point>") == (111, 222)
    assert parse_point("Step 2 candidate box is not visible: [10, 20]") is None

    f = mkframe(200, 100, ox=0, oy=0, s=1.0, val=30)
    before = f.image.copy()
    out = annotate_som(f, [(3, Rect(10, 4, 16, 16))])
    assert np.array_equal(f.image, before)
    assert not np.array_equal(out.image, before)


def test_step_som_grounding_and_zoom_crop(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json, threading
    from fastcua.ax import AXNode
    from fastcua.config import Config
    from fastcua.grounding import Grounder, Perception
    import fastcua.grounding as grounding_mod

    # 1) Step.som resolution via Perception.som_nodes
    cfg = Config()
    f = mkframe(1600, 1000, ox=0, oy=30, s=2.0, val=240)
    nodes = [
        AXNode(None, "AXButton", "Named", "", "", "", Rect(10, 40, 60, 24), 1),
        AXNode(None, "AXButton", "", "", "", "", Rect(700, 60, 24, 24), 2),
    ]
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: True)
    p = Perception(cfg, frame=f, info={"pid": 1})
    p._ax = _ImmediateFuture(nodes)
    g = Grounder(cfg)
    h = g.locate(Step.from_dict({"action": "click", "som": 1}), p)
    assert h is not None and h.source == "som-ax" and (h.x, h.y) == (712.0, 72.0)

    # 2) Coarse-to-fine zoom crop over HTTP mock
    sizes = []
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            import base64, io
            from PIL import Image
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            url = req["messages"][1]["content"][0]["image_url"]["url"]
            im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
            sizes.append(im.size)
            reply = "500 500" if im.size[0] >= 1200 else "750 250"
            body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *a): pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg2 = Config()
        cfg2.grounder.base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        cfg2.grounder.model = "Qwen/Qwen3-VL-8B"
        cfg2.grounder_max_side = 800
        g2 = Grounder(cfg2)
        p2 = Perception(cfg2, frame=f, info={})
        hz = g2.locate(Step.from_dict({"action": "click", "target": "tiny icon"}), p2)
        assert hz is not None and hz.source == "vlm-zoom" and hz.conf == 0.86 and len(sizes) == 2
    finally:
        srv.shutdown()


class _ImmediateFuture:
    def __init__(self, v):
        self._v = v
    def result(self, timeout=None):
        return self._v


def test_cjk_hedge_does_not_preempt_ocr_and_runlog_flushes(monkeypatch, tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    import fastcua.grounding as grounding_mod
    from fastcua.config import Config
    from fastcua.grounding import Grounder, Perception
    from fastcua.telemetry import RunLog

    img = Image.new("RGB", (1200, 700), "white")
    d = ImageDraw.Draw(img)
    fnt = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 40)
    d.text((600, 400), "保存文件", fill="black", font=fnt)
    f = Frame(np.array(img), 0.0, 0.0, 2.0)

    cfg = Config()
    cfg.grounder.base_url = "http://127.0.0.1:9/v1"
    cfg.grounder.model = "Qwen/Qwen3-VL-8B"
    cfg.vlm_hedge_ms = 50
    cfg.vlm_cjk_hedge_ms = 2000

    vlm_called = {"n": 0}
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(grounding_mod.vlm, "ground_with_zoom", lambda *a, **kw: (vlm_called.__setitem__("n", vlm_called["n"] + 1) or None))

    # Run real Vision OCR, but keep its cold start out of the hedge decision.
    # Check the selected deadline even when the cached result arrives immediately.
    from unittest.mock import patch

    perception = Perception(cfg, frame=f, info={})
    perception.ocr_future(accurate=True).result(timeout=15)
    with patch.object(grounding_mod, "wait", wraps=grounding_mod.wait) as waits:
        hit = Grounder(cfg).locate(Step("click", label="保存文件", target="save"), perception)
    assert cfg.vlm_hedge_ms / 1000 < waits.call_args_list[0].kwargs["timeout"] <= cfg.vlm_cjk_hedge_ms / 1000
    assert hit is not None and hit.source == "ocr" and vlm_called["n"] == 0

    rl = RunLog(tmp_path, "shot flush", save_shots=True)
    name = rl.shot(f, "click")
    rl.close()
    assert name and (rl.dir / name).exists()


def test_cli_new_flags_parsing():
    from fastcua.cli import _build_parser, _shot_flag

    p = _build_parser()
    a_obs = p.parse_args(["observe", "--som", "--roi", "top-right", "--no-shot"])
    assert a_obs.som and a_obs.roi == "top-right" and _shot_flag(a_obs) is False
    a_act = p.parse_args(["act", "[]", "--shot"])
    assert _shot_flag(a_act) is True
    a_loc = p.parse_args(["locate", "--som", "2", "--roi", "toolbar"])
    assert a_loc.som == 2 and a_loc.roi == "toolbar"


def test_screen_locked_fast_fail_and_cli_exit(monkeypatch, capsys):
    import Quartz
    from fastcua import capture as cap_mod
    from fastcua import cli as cli_mod

    monkeypatch.setattr(Quartz, "CGSessionCopyCurrentDictionary", lambda: {"CGSSessionScreenIsLocked": 1})
    assert cap_mod.is_screen_locked() is True
    with pytest.raises(cap_mod.ScreenLockedError):
        cap_mod.capture(Rect(0, 0, 100, 100))
    with pytest.raises(cap_mod.ScreenLockedError):
        cap_mod.capture_active_window()
    rect, info = cap_mod.frontmost_window()
    assert rect is None and info.get("locked") is True

    assert cli_mod.dispatch(["doctor"]) == 1
    out_doc = capsys.readouterr().out
    assert "LOCKED" in out_doc and "skipped" in out_doc

    assert cli_mod.dispatch(["observe"]) == 1
    assert cli_mod.dispatch(["locate", "foo"]) == 1
    capsys.readouterr()


def test_agent_report_no_empty_ms_and_safety_calculator(monkeypatch, capsys, tmp_path):
    import builtins
    import fastcua.agent as agent_mod
    from fastcua.config import Config
    from fastcua.safety import Safety, looks_dangerous

    assert looks_dangerous("删除", bundle="com.apple.calculator") is False
    assert looks_dangerous("清除", bundle="com.apple.calculator") is False
    assert looks_dangerous("确认付款", bundle="com.apple.calculator") is True
    assert looks_dangerous("删除", bundle="com.apple.finder") is True

    monkeypatch.setattr(builtins, "input", lambda _p="": (_ for _ in ()).throw(EOFError))
    assert Safety._tty_confirm("click [删除]") is False
    assert "--yes-dangerous" in capsys.readouterr().out

    cfg = Config()
    cfg.home = tmp_path
    a = agent_mod.Agent(cfg, verbose=True)
    a._report(agent_mod.StepResult(False, Step("open_app", text="Missing"), "action error: boom"))
    out = capsys.readouterr().out
    assert "( ms)" not in out and "action error: boom" in out


def test_step_drag_move_triple_click_scroll_x_and_open_fallback(monkeypatch, tmp_path):
    import types
    import fastcua.agent as agent_mod
    import fastcua.grounding as grounding_mod
    from fastcua.config import Config

    s1 = Step.from_dict({"action": "scroll", "scroll_x": -4})
    assert s1.scroll == 0 and s1.scroll_x == -4
    s2 = Step.from_dict({"action": "scroll", "dx": -6, "scroll": 2})
    assert s2.scroll == 2 and s2.scroll_x == -6

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    f0 = mkframe(400, 300, ox=0, oy=0, s=1.0, val=10)
    f1 = mkframe(400, 300, ox=0, oy=0, s=1.0, val=210)
    info = {"pid": 77, "app": "Python", "bundle": "", "window_title": "FastCUA Native Lab"}
    calls = []

    monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1200, 900))
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (Rect(0, 0, 400, 300), dict(info)))
    monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: (f0, dict(info)))
    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)

    toggle = {"n": 0}
    def cap(region=None):
        toggle["n"] += 1
        return f0 if toggle["n"] == 1 else f1
    monkeypatch.setattr(agent_mod, "capture", cap)

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False
    a.input.move = lambda x, y: calls.append(("move", x, y))
    a.input.click = lambda x, y, btn="left", count=1: calls.append(("click", x, y, btn, count))
    a.input.drag = lambda x1, y1, x2, y2, duration_ms=180.0: calls.append(("drag", x1, y1, x2, y2))
    a.input.scroll = lambda x, y, dy=-5, dx=0: calls.append(("scroll", x, y, dy, dx))

    toggle["n"] = 0
    r_move = a.execute(Step.from_dict({"action": "move", "xy": [50, 60]}), prefetch_next=False)
    assert r_move.ok and r_move.method == "move" and calls[-1] == ("move", 50.0, 60.0)

    toggle["n"] = 0
    r_tri = a.execute(Step.from_dict({"action": "triple_click", "xy": [40, 40]}), prefetch_next=False)
    assert r_tri.ok and calls[-1] == ("click", 40.0, 40.0, "left", 3)

    toggle["n"] = 0
    r_drag = a.execute(Step.from_dict({"action": "drag", "xy": [20, 30], "dx": 90, "dy": -10}), prefetch_next=False)
    assert r_drag.ok and r_drag.method == "drag" and calls[-1] == ("drag", 20.0, 30.0, 110.0, 20.0)

    r_scr = a.execute(Step.from_dict({"action": "scroll", "scroll_x": -5, "expect": {"type": "none"}}), prefetch_next=False)
    assert r_scr.ok and calls[-1] == ("scroll", 200.0, 150.0, 0, -5)

    # open_app falls back to _activate_running_app when `open -a` returns non-zero
    info_other = {"pid": 1, "app": "Terminal", "bundle": "com.apple.Terminal", "window_title": "sh"}
    state = {"pid": 1}
    monkeypatch.setattr(agent_mod, "frontmost_window",
                        lambda: (Rect(0, 0, 400, 300), dict(info if state["pid"] == 77 else info_other)))
    monkeypatch.setattr(agent_mod.subprocess, "run", lambda *a, **kw: types.SimpleNamespace(returncode=1, stderr="not found", stdout=""))
    monkeypatch.setattr(agent_mod, "_activate_running_app", lambda name: state.__setitem__("pid", 77) or 77)
    r_open = a.execute(Step.from_dict({"action": "open_app", "text": "FastCUA Native Lab", "expect": {"type": "changes"}}), prefetch_next=False)
    assert r_open.ok and r_open.method == "activate-pid"


def test_ax_snapshot_discovers_menu_sheet_and_unclipped_menuitem(monkeypatch):
    from fastcua import ax as ax_mod
    from fastcua.config import Config
    from fastcua.grounding import Grounder, Perception

    win = object()
    menu = object()
    sheet = object()
    app = object()

    attrs = {
        (app, "AXFocusedWindow"): win,
        (app, "AXChildren"): [menu, sheet, win],
        (app, "AXWindows"): [win],
        (menu, "AXRole"): "AXMenu",
        (sheet, "AXRole"): "AXSheet",
        (win, "AXRole"): "AXWindow",
        (win, "AXSubrole"): "AXStandardWindow",
    }
    monkeypatch.setattr(ax_mod, "app_element", lambda pid: app)
    monkeypatch.setattr(ax_mod, "_attr", lambda el, name: attrs.get((el, name)))
    monkeypatch.setattr(ax_mod, "_same_el", lambda a, b: a is b)

    n_win = ax_mod.AXNode(win, "AXWindow", "Main", "", "", "", Rect(0, 0, 300, 300), 0)
    n_menu_item = ax_mod.AXNode(object(), "AXMenuItem", "触发右键动作", "", "", "", Rect(350, 320, 120, 22), 1)
    n_sheet_btn = ax_mod.AXNode(object(), "AXButton", "确认修改", "", "", "", Rect(100, 200, 80, 28), 1)
    mapping = {win: [n_win], menu: [n_menu_item], sheet: [n_sheet_btn]}
    monkeypatch.setattr(ax_mod, "walk", lambda root, max_nodes=4000, time_budget_s=0.25, **kw: list(mapping.get(root, []))[:max_nodes])

    nodes = ax_mod.snapshot(pid=123, max_nodes=2)
    assert len(nodes) == 2 and nodes[0] is n_win and nodes[1] is n_menu_item

    all_nodes = ax_mod.snapshot(pid=123, max_nodes=10)
    assert any(n.title == "触发右键动作" for n in all_nodes) and any(n.title == "确认修改" for n in all_nodes)

    # Off-window AXMenuItem still found cleanly by _ax_locate when roi is None
    cfg = Config()
    cfg.grounder.model = ""
    f = mkframe(300, 300, ox=0, oy=0, s=1.0, val=255)
    p = Perception(cfg, frame=f, info={"pid": 123})
    p._ax = _ImmediateFuture(all_nodes)
    monkeypatch.setattr("fastcua.grounding.ax.is_trusted", lambda prompt=False: True)
    hit = Grounder(cfg).locate(Step.from_dict({"action": "click", "label": "触发右键动作"}), p)
    assert hit is not None and hit.source == "ax" and (hit.x, hit.y) == (410.0, 331.0)


def test_wave2_geometry_plan_vlm_som_regressions():
    from fastcua.ax import AXNode, som_candidates

    # Resized extreme aspect ratio preserves independent X/Y mapping
    tall = Frame(np.zeros((2000, 3, 3), np.uint8), 0.0, 0.0, 1.0)
    rs = tall.resized(1280)
    _, sy = rs.to_screen(0, 1280)
    assert sy == pytest.approx(2000.0, abs=1e-3)

    # Sub-pixel crop_screen never returns 0-width frame
    f_sub = mkframe(200, 100, ox=-1920.0, oy=-200.0, s=1.0, val=128)
    tiny = f_sub.crop_screen(Rect(-1920.0, -200.0, 0.2, 50.0))
    assert tiny.width >= 1 and tiny.height >= 1 and len(tiny.encode_jpeg()) > 0

    # Explicit None in scroll / scroll_x & non-string action in parse_plan
    s_none = Step.from_dict({"action": "scroll", "scroll_x": 3, "scroll": None})
    assert s_none.scroll == 0 and s_none.scroll_x == 3
    s_dx = Step.from_dict({"action": "scroll", "scroll_x": None, "dx": 4})
    assert s_dx.scroll == 0 and s_dx.scroll_x == 4
    pl = parse_plan('{"status":"done","steps":[{"action":123},{"action":"wait","text":"0.1"}]}')
    assert len(pl.steps) == 1 and pl.steps[0].action == "wait"

    # List prefix parsing
    assert parse_point("1. (500, 300)") == (500.0, 300.0)
    assert parse_point("1. 500 300") == (500.0, 300.0)

    # SoM row clustering resists 2pt jitter across fixed 12pt grid boundary (y=5.5 vs 7.5)
    clip = Rect(0, 0, 400, 200)
    n1 = AXNode(None, "AXButton", "", "", "", "", Rect(100, 5.5, 20, 20), 1)
    n2 = AXNode(None, "AXButton", "", "", "", "", Rect(20, 7.5, 20, 20), 1)
    som = som_candidates([n1, n2], clip=clip)
    assert [n.rect.x for n in som] == [20, 100]


def test_wave2_safety_skills_telemetry_agent_cli_regressions(monkeypatch, tmp_path, capsys):
    import json, time
    import fastcua.agent as agent_mod
    import fastcua.cli as cli_mod
    import fastcua.grounding as grounding_mod
    from fastcua.config import Config
    from fastcua.safety import looks_dangerous
    from fastcua.skills import Anchor, SkillStore
    from fastcua.telemetry import RunLog

    # Word boundaries prevent false positives on benign UI words
    assert looks_dangerous("Sender Name") is False
    assert looks_dangerous("Formatting Options") is False
    assert looks_dangerous("Confirm Payment") is True

    # RunLog unique millisecond dirs in the same second
    r1 = RunLog(tmp_path / "runs", "a", save_shots=False)
    r2 = RunLog(tmp_path / "runs", "b", save_shots=False)
    assert r1.dir != r2.dir
    r1.close(); r2.close()

    # SkillStore survives corrupt / extra-field JSON
    st = SkillStore(tmp_path / "skills")
    k = st.make_key("task x", "com.example.app")
    (tmp_path / "skills" / f"{k}.json").write_text(json.dumps({
        "key": k, "task": "task x", "bundle": "com.example.app",
        "extra_unknown": 1,
        "steps": [{"step": {"action": "wait", "text": "0"}, "anchor": {"label": "ok", "future_field": 2}}],
    }))
    assert st.find_for_task("task x", "com.example.app") is not None
    bad_k = st.make_key("corrupt", "com.example.app")
    (tmp_path / "skills" / f"{bad_k}.json").write_text("{corrupt")
    assert st.find_for_task("corrupt", "com.example.app") is None

    # Agent checks: negative wait, empty wait_for, non-scalar timeout, drag roi, right_click/drag danger, ax.set_value note_inject
    cfg = Config(); cfg.home = tmp_path; cfg.save_screenshots = False
    f0 = mkframe(400, 300, ox=0, oy=0, s=1.0, val=0)
    f1 = mkframe(400, 300, ox=0, oy=0, s=1.0, val=220)
    info = {"pid": 1, "app": "App", "bundle": "com.example.app", "window_title": "W"}
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (Rect(0, 0, 400, 300), dict(info)))
    monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1000, 1000))
    monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: (f0, dict(info)))
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: False)
    toggle = {"n": 0}
    monkeypatch.setattr(agent_mod, "capture", lambda region=None: f0 if toggle.__setitem__("n", toggle["n"] + 1) or toggle["n"] == 1 else f1)

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False

    # Negative wait shouldn't sleep 1s
    t0 = time.monotonic()
    rw = a.execute(Step.from_dict({"action": "wait", "text": "-5", "expect": {"type": "none"}}), prefetch_next=False)
    assert rw.ok and (time.monotonic() - t0) < 0.2

    # Empty wait_for shouldn't silently succeed, non-scalar timeout_s shouldn't raise TypeError
    rwf = a.execute(Step.from_dict({"action": "wait_for", "expect": {"type": "text_appears", "timeout_s": [1]}}), prefetch_next=False)
    assert rwf.ok is False and "requires" in rwf.msg

    # drag/right_click safety check
    a.safety.confirm_fn = lambda _d: False
    a.safety.confirm_dangerous = True
    assert a.execute(Step.from_dict({"action": "right_click", "label": "Delete", "xy": [10, 10]}), prefetch_next=False).ok is False
    assert a.execute(Step.from_dict({"action": "drag", "xy": [10, 10], "to_label": "Trash"}), prefetch_next=False).ok is False
    a.safety.confirm_dangerous = False

    # drag with roi="left" locating to_label on right half (unrestricted to source roi)
    drags = []
    a.input.drag = lambda x1, y1, x2, y2, duration_ms=180.0: drags.append((x1, y1, x2, y2))
    a.grounder.locate = lambda st, p: agent_mod.Hit(320.0, 150.0, "ax", 1.0) if st.label == "Dst" else agent_mod.Hit(50.0, 150.0, "ax", 1.0)
    toggle["n"] = 0
    r_drg = a.execute(Step.from_dict({"action": "drag", "label": "Src", "roi": "left", "to_label": "Dst"}), prefetch_next=False)
    assert r_drg.ok and drags == [(50.0, 150.0, 320.0, 150.0)]

    assert cli_mod.dispatch(["act", "{bad json"]) == 1
    assert "invalid input" in capsys.readouterr().out

    # CLI refuses re-executing side-effecting act after daemon timeout
    monkeypatch.setenv("FASTCUA_HOME_DIR", str(tmp_path / ".fastcua"))
    monkeypatch.setattr(cli_mod, "_ensure_daemon", lambda: True)
    monkeypatch.setattr(cli_mod, "_rpc", lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("rpc timed out")))
    called = {"dispatch": 0}
    monkeypatch.setattr(cli_mod, "dispatch", lambda *a, **kw: called.__setitem__("dispatch", 1) or 0)
    assert cli_mod.main(["act", "[]"]) == 1 and called["dispatch"] == 0
    assert "refusing to re-execute" in capsys.readouterr().out


def test_wave3_daemon_pool_actions_skills_regressions(monkeypatch, tmp_path):
    import os
    import threading
    import fastcua.agent as agent_mod
    import fastcua.daemon as daemon_mod
    import fastcua.grounding as grounding_mod
    from fastcua.actions import Input
    from fastcua.config import Config
    from fastcua.grounding import Grounder, Perception

    # 1. Config reads FASTCUA_MAX_ROUNDS & daemon _temp_env clears omitted FASTCUA_* vars
    monkeypatch.setenv("FASTCUA_MAX_ROUNDS", "4")
    monkeypatch.setenv("FASTCUA_OCR_ACCURATE", "1")
    assert Config().max_rounds == 4
    with daemon_mod._temp_env({}):
        assert "FASTCUA_OCR_ACCURATE" not in os.environ
        assert Config().max_rounds == 25
    assert os.environ.get("FASTCUA_OCR_ACCURATE") == "1"

    class _DeadConn:
        def sendall(self, _data):
            raise BrokenPipeError("client disconnected")
    daemon_mod._safe_send(_DeadConn(), {"ok": True})

    # RPC input is untrusted. Validate shape before touching argv, env, cwd, or mtime.
    fields = daemon_mod._validated_rpc_fields({
        "op": "cli",
        "argv": ["observe"],
        "env": {"FASTCUA_TEST_FLAG": "1"},
        "cwd": str(tmp_path),
        "mtime": "1.25",
    })
    assert fields == ("cli", ["observe"], {"FASTCUA_TEST_FLAG": "1"}, str(tmp_path), 1.25)
    for bad in (
        {"argv": ["observe", 1]},
        {"env": {"FASTCUA_TEST_FLAG": 1}},
        {"cwd": 123},
        {"mtime": "invalid"},
    ):
        with pytest.raises(ValueError, match="bad request"):
            daemon_mod._validated_rpc_fields(bad)

    # 2. Actions: del / opt aliases, trailing space filtering, empty error
    inp = Input()
    posted = []
    monkeypatch.setattr(inp, "_post", lambda ev: posted.append(ev))
    inp.hotkey("opt", "del")
    inp.hotkey(" cmd ", " ")
    assert len(posted) > 0
    with pytest.raises(ValueError):
        inp.hotkey(" ", "")

    # 3. Grounder: slow VLM pool does not starve fast OCR pool
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)
    f = mkframe(400, 300, ox=0, oy=0, s=1.0, val=255)
    # Keep the VLM workers occupied until OCR returns. Test independence
    # directly instead of comparing two short wall-clock durations on CI.
    release = threading.Event()
    workers = grounding_mod._vlm_pool._max_workers
    ready = threading.Barrier(workers + 1, timeout=10)

    def hold_worker():
        ready.wait()
        return release.wait(timeout=10)

    futs = [grounding_mod._vlm_pool.submit(hold_worker) for _ in range(workers)]
    try:
        ready.wait()
        cfg = Config()
        cfg.grounder.model = ""
        cfg.ocr_accurate = False  # override FASTCUA_OCR_ACCURATE from step 1
        p = Perception(cfg, frame=f, info={})
        p._ocr_fast = _ImmediateFuture([grounding_mod.ocr.OCRLine("Save", Rect(0, 0, 80, 20), 1.0)])
        hit = Grounder(cfg).locate(Step("click", label="Save"), p)
        assert hit is not None and hit.source == "ocr"
        assert all(not fut.done() for fut in futs)
    finally:
        release.set()
        for fut in futs:
            fut.result(timeout=10)

    # 4. Skills single-pass normalization & fill + drag to_label/to_target templatization
    assert normalize_task("open ab and a", {"p1": "a", "p2": "ab"}) == "open {p2} and {p1}"
    assert normalize_task("open 12 and 2", {"p1": "2", "p2": "12"}) == "open {p2} and {p1}"
    assert fill("open {p1} and {p2}", {"p1": "{p2}", "p2": "SAFE"}) == "open {p2} and SAFE"

    cfg2 = Config(); cfg2.home = tmp_path; cfg2.save_screenshots = False
    a = agent_mod.Agent(cfg2, verbose=False)
    sk_key = a.skills.make_key("drag {src} to {dst}", "com.example")
    st_drag = Step("drag", label="src_box", to_label="dst_box", to_target="right bin")
    a._save_skill(sk_key, "drag src_box to dst_box", {"src": "src_box", "dst": "dst_box"}, "com.example",
                  [(st_drag, None, agent_mod.Hit(10, 10, "ax", 1.0), Perception(cfg2, frame=f, info={}))])
    saved = a.skills.load(sk_key)
    assert saved.steps[0].step["label"] == "{src}" and saved.steps[0].step["to_label"] == "{dst}"

    # 5. Non-dict Step.expect never crashes Step or Agent.execute; non-finite nan wait doesn't propagate
    bad_st = Step("wait", text="nan", expect="bad-str")  # type: ignore[arg-type]
    assert isinstance(bad_st.expect, dict)
    assert agent_mod._safe_float("nan", 1.0, 0.0, 5.0) == 1.0
    assert agent_mod._safe_float("inf", 1.0, 0.0, 5.0) == 1.0


def test_wave4_ocr_stability_vlm_ax_agent_config_regressions(monkeypatch):
    import json
    import time
    from unittest import mock
    import numpy as np
    import fastcua.agent as agent_mod
    import fastcua.ax as ax_mod
    import fastcua.ocr as ocr_mod
    import fastcua.stability as stab_mod
    import fastcua.vlm as vlm_mod
    from fastcua.capture import ScreenLockedError
    from fastcua.config import Config, ModelEndpoint
    from fastcua.geometry import Frame, Rect

    # 1. OCR <= 2px short-circuit avoids Vision Code=13
    for h, w in ((1, 1), (2, 2), (2, 20), (20, 2)):
        assert ocr_mod.recognize(Frame(np.zeros((h, w, 3), dtype=np.uint8), 0, 0, 1.0)) == []

    # 2. stability.thumb channel support + mask non-mutation + max_total_s & transient grab
    gray = np.full((20, 20), 200, dtype=np.uint8)
    t2d = stab_mod.thumb(Frame(gray, 0, 0, 1.0), masks=[Rect(0, 0, 10, 10)])
    assert t2d.shape == (20, 20) and t2d[0, 0] == 0 and gray[0, 0] == 200
    assert stab_mod.thumb(Frame(np.zeros((20, 20, 1), dtype=np.uint8), 0, 0, 1.0)).shape == (20, 20)
    assert stab_mod.thumb(Frame(np.zeros((20, 20, 4), dtype=np.uint8), 0, 0, 1.0)).shape == (20, 20)

    fa = mkframe(100, 100, ox=0, oy=0, s=1.0, val=10)
    base = stab_mod.thumb(fa)
    t0 = time.monotonic()
    wr_cap = stab_mod.wait_change_and_settle(
        lambda: fa, base, change_timeout_s=0.5, max_total_s=0.05, poll_ms=10, settle_ms=50
    )
    assert (time.monotonic() - t0) < 0.2 and wr_cap.changed is False

    calls = [0]
    def flaky_grab():
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("transient capture blip")
        return fa
    wr_flaky = stab_mod.wait_change_and_settle(flaky_grab, base, change_timeout_s=0.06, poll_ms=10)
    assert wr_flaky.changed is False and calls[0] >= 2

    with pytest.raises(ScreenLockedError):
        stab_mod.wait_change_and_settle(lambda: (_ for _ in ()).throw(ScreenLockedError("locked")), base)

    # 3. vlm.chat raises clear RuntimeError (never raw IndexError) on empty choices
    class _FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"choices": []}
    class _FakeClient:
        def post(self, *a, **kw): return _FakeResp()
    monkeypatch.setattr(vlm_mod, "_client", lambda _ep: _FakeClient())
    with pytest.raises(RuntimeError, match="missing choices"):
        vlm_mod.chat(ModelEndpoint("http://127.0.0.1:9", "k", "m"), [{"role": "user", "content": "hi"}])

    # 4. ax._s ignores bool, and role_hint prefers exact AXButton over AXRadioButton
    assert ax_mod._s(True) == "" and ax_mod._s(False) == "" and ax_mod._s(0) == "0"
    btn = ax_mod.AXNode(None, "AXButton", "Option A", "", "", "", Rect(0, 0, 60, 24), 1)
    rdo = ax_mod.AXNode(None, "AXRadioButton", "Option A", "", "", "", Rect(0, 0, 60, 24), 1)
    assert ax_mod.match_score(btn, "Option", role_hint="button") > ax_mod.match_score(rdo, "Option", role_hint="button")

    # 5. _activate_running_app prefers Regular(0) / Accessory(1) over Prohibited(2)
    class _FakeRA:
        def __init__(self, pid, loc, policy):
            self._pid, self._loc, self._pol = pid, loc, policy
        def bundleIdentifier(self): return f"com.example.{self._pid}"
        def localizedName(self): return self._loc
        def executableURL(self): return None
        def processIdentifier(self): return self._pid
        def activationPolicy(self): return self._pol
        def activateWithOptions_(self, _opts): return True

    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda: False)
    prohibited = _FakeRA(901, "Helper", 2)
    regular = _FakeRA(902, "My Helper App", 0)
    accessory = _FakeRA(903, "Menu Helper", 1)
    with mock.patch("AppKit.NSWorkspace") as m_ws, mock.patch("AppKit.NSRunningApplication") as m_ra:
        m_ws.sharedWorkspace.return_value.runningApplications.return_value = [prohibited, regular]
        m_ra.runningApplicationWithProcessIdentifier_.side_effect = lambda pid: {901: prohibited, 902: regular}.get(pid)
        assert agent_mod._activate_running_app("Helper") == 902

        m_ws.sharedWorkspace.return_value.runningApplications.return_value = [prohibited, accessory]
        m_ra.runningApplicationWithProcessIdentifier_.side_effect = lambda pid: {901: prohibited, 903: accessory}.get(pid)
        assert agent_mod._activate_running_app("Helper") == 903

    # 6. Config falls back cleanly on empty booleans and invalid/nan numbers
    monkeypatch.setenv("FASTCUA_VLM_ZOOM_CROP", "")
    monkeypatch.setenv("FASTCUA_OCR_ACCURATE", "  ")
    monkeypatch.setenv("FASTCUA_MAX_ROUNDS", "not-an-int")
    monkeypatch.setenv("FASTCUA_CHANGE_TIMEOUT", "nan")
    cfg = Config()
    assert cfg.vlm_zoom_crop is True
    assert cfg.ocr_accurate is False
    assert cfg.max_rounds == 25
    assert cfg.change_timeout_s == 1.0


def test_wave5_concurrency_and_safety_regressions(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from fastcua.safety import looks_dangerous
    from fastcua.telemetry import RunLog

    # 1. Atomic RunLog directory creation under 16 concurrent threads (no collisions)
    def _mk(i: int):
        rl = RunLog(tmp_path, f"t-{i}", save_shots=False)
        rl.log({"event": "tick", "i": i})
        d = rl.dir
        rl.close()
        return d

    with ThreadPoolExecutor(max_workers=16) as pool:
        dirs = list(pool.map(_mk, range(16)))
    assert len(set(dirs)) == 16

    # 2. Refined DANGEROUS patterns: no benign Format false positive, high-risk phrases caught
    assert looks_dangerous("Format") is False
    assert looks_dangerous("Formatting Options") is False
    assert looks_dangerous("Reset zoom") is False
    assert looks_dangerous("payslip") is False
    assert looks_dangerous("submitter") is False
    assert looks_dangerous("Format Disk") is True
    assert looks_dangerous("格式化") is True
    assert looks_dangerous("Reset to Factory") is True
    assert looks_dangerous("Factory Reset") is True
    assert looks_dangerous("rm -rf /tmp/foo") is True
    assert looks_dangerous("Move to Trash") is True
    assert looks_dangerous("拖到废纸篓") is True


# ---------------- P0 + P1 speed & accuracy optimizations ----------------

def test_ax_enabled_near_index_summarize_priority_and_electron(monkeypatch):
    from fastcua import ax as ax_mod

    vis = Rect(0, 0, 1000, 700)
    disabled_btn = ax_mod.AXNode(None, "AXButton", "Save", "", "", "", Rect(50, 50, 60, 24), 1, enabled=False)
    enabled_btn = ax_mod.AXNode(None, "AXButton", "Save", "", "", "", Rect(50, 120, 60, 24), 1, enabled=True)
    hits = ax_mod.find("Save", [disabled_btn, enabled_btn], visible=vis)
    assert hits[0][1] is enabled_btn and hits[0][0] > hits[1][0]

    # Duplicate buttons disambiguated by near anchor
    edit_top = ax_mod.AXNode(None, "AXButton", "编辑", "", "", "", Rect(400, 100, 50, 24), 1)
    edit_bot = ax_mod.AXNode(None, "AXButton", "编辑", "", "", "", Rect(400, 300, 50, 24), 1)
    hits_near = ax_mod.find("编辑", [edit_top, edit_bot], visible=vis, near=(120.0, 310.0))
    assert hits_near[0][1] is edit_bot

    # summarize prioritizes interactive controls over StaticText flood and deduplicates StaticText
    flood = [ax_mod.AXNode(None, "AXStaticText", f"Para {i}", "", "", "", Rect(10, i * 10, 200, 10), 1) for i in range(10)]
    flood.append(ax_mod.AXNode(None, "AXStaticText", "Para 0", "", "", "", Rect(10, 110, 200, 10), 1))
    flood.append(ax_mod.AXNode(None, "AXButton", "Submit", "", "", "", Rect(10, 200, 80, 28), 1))
    summary = ax_mod.summarize(flood, limit=5, clip=vis).splitlines()
    assert summary[0] == "Button:'Submit'" and len(summary) == 5

    # maybe_enable_electron_ax runs once per PID for Chromium/Electron bundles only
    called = []
    ax_mod._electron_enabled_pids.clear()
    monkeypatch.setattr(ax_mod, "enable_electron_ax", lambda pid: called.append(pid))
    ax_mod.maybe_enable_electron_ax(101, "com.apple.Safari")
    ax_mod.maybe_enable_electron_ax(102, "com.microsoft.VSCode")
    ax_mod.maybe_enable_electron_ax(102, "com.microsoft.VSCode")
    ax_mod.maybe_enable_electron_ax(103, "com.tencent.xinWeChat")
    assert called == [102, 103]


def test_grounder_ax_lead_skips_ocr_role_guard_near_index_and_vlm_snap(monkeypatch):
    import fastcua.grounding as grounding_mod
    from fastcua import ax as ax_mod
    from fastcua.config import Config
    from fastcua.grounding import Grounder, Perception
    from fastcua.vlm import GroundResult

    cfg = Config()
    cfg.ax_lead_ms = 50
    cfg.grounder.model = ""
    f = mkframe(800, 600, ox=0, oy=0, s=1.0, val=255)
    nodes = [
        ax_mod.AXNode(None, "AXStaticText", "张三", "", "", "", Rect(40, 100, 60, 20), 1),
        ax_mod.AXNode(None, "AXButton", "编辑", "", "", "", Rect(200, 100, 50, 24), 1),
        ax_mod.AXNode(None, "AXStaticText", "李四", "", "", "", Rect(40, 240, 60, 20), 1),
        ax_mod.AXNode(None, "AXButton", "编辑", "", "", "", Rect(200, 240, 50, 24), 1),
    ]
    ocr_calls = {"n": 0}
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: True)
    monkeypatch.setattr(grounding_mod.ocr, "recognize", lambda *a, **kw: (ocr_calls.__setitem__("n", ocr_calls["n"] + 1) or []))

    p = Perception(cfg, frame=f, info={"pid": 1})
    p._ax = _ImmediateFuture(nodes)
    g = Grounder(cfg)

    # 1) AX hits cleanly -> OCR is never even started
    h_near = g.locate(Step.from_dict({"action": "click", "label": "编辑", "near": "李四"}), p)
    assert h_near is not None and h_near.source == "ax" and h_near.y == pytest.approx(252.0)
    assert ocr_calls["n"] == 0

    # 2) index=2 selects second duplicate button
    h_idx = g.locate(Step.from_dict({"action": "click", "label": "编辑", "index": 2}), p)
    assert h_idx is not None and h_idx.y == pytest.approx(252.0)

    # 3) VLM hit snaps onto nearby enabled AX control
    cfg2 = Config()
    cfg2.grounder.base_url = "http://127.0.0.1:9/v1"
    cfg2.grounder.model = "Qwen3-VL-8B"
    monkeypatch.setattr(grounding_mod.vlm, "ground_with_zoom", lambda *a, **kw: GroundResult(212.0, 248.0, 0.74))
    h_vlm = Grounder(cfg2).locate(Step.from_dict({"action": "click", "target": "second edit icon"}), p)
    assert h_vlm is not None and h_vlm.source == "vlm-ax" and h_vlm.node is nodes[3]
    assert (h_vlm.x, h_vlm.y) == (225.0, 252.0)


def test_ocr_cgimage_and_roi_crop():
    from PIL import Image, ImageDraw, ImageFont
    from fastcua import ocr as ocr_mod

    img = Image.new("RGB", (800, 400), "white")
    d = ImageDraw.Draw(img)
    fnt = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 36)
    d.text((40, 40), "TopLeft", fill="black", font=fnt)
    d.text((540, 280), "BottomRight", fill="black", font=fnt)
    f = Frame(np.array(img), 100.0, 50.0, 1.0)

    # ROI crop restricts OCR to bottom-right quadrant and maps coordinates back to screen points
    roi = Rect(500.0, 250.0, 400.0, 200.0)
    lines = ocr_mod.recognize(f, ("en-US",), accurate=False, roi=roi)
    texts = " ".join(l.text for l in lines)
    assert "BottomRight" in texts and "TopLeft" not in texts
    br = [l for l in lines if "BottomRight" in l.text][0]
    assert br.rect.cx > 600 and br.rect.cy > 320


def test_parameterized_skill_anchor_retargets_new_param_and_local_template(monkeypatch, tmp_path):
    from fastcua import ax as ax_mod
    from fastcua.config import Config
    from fastcua.grounding import Hit, Perception
    from fastcua.skills import SkillStore, fill_anchor, templatize_anchor

    cfg = Config()
    cfg.home = tmp_path
    st = SkillStore(tmp_path / "skills")
    f = mkframe(800, 600, ox=0, oy=0, s=1.0, val=180)
    # Draw distinct textured patch at (300, 200)
    f.image[176:224, 276:324] = np.arange(48 * 48 * 3, dtype=np.uint8).reshape(48, 48, 3)

    n_zs = ax_mod.AXNode(None, "AXButton", "张三", "", "", "", Rect(100, 100, 80, 28), 1)
    n_ls = ax_mod.AXNode(None, "AXButton", "李四", "", "", "", Rect(100, 260, 80, 28), 1)
    p = Perception(cfg, frame=f, info={"pid": 1})
    p._ax = _ImmediateFuture([n_zs, n_ls])

    # Record anchor on "张三", templatize with name="张三", then fill with name="李四"
    raw_anc = st.make_anchor("k1", 0, Hit(140.0, 114.0, "ax", 1.0, n_zs.rect, n_zs), p)
    t_anc = templatize_anchor(raw_anc, {"name": "张三"})
    assert t_anc.parameterized is True and t_anc.ax_sig["title"] == "{name}" and t_anc.tpl is None
    f_anc = fill_anchor(t_anc, {"name": "李四"})
    hit = st.locate(f_anc, Step("click", label="李四"), p)
    assert hit is not None and hit.node is n_ls and hit.source == "anchor-ax"

    # Non-parameterized local neighborhood template match finds textured patch accurately
    tpl_anc = st.make_anchor("k2", 0, Hit(300.0, 200.0, "xy", 1.0), p)
    assert tpl_anc.tpl is not None
    thit = st._match_template(tpl_anc, f, exp=(300.0, 200.0))
    assert thit is not None and abs(thit.x - 300.0) <= 2.0 and abs(thit.y - 200.0) <= 2.0


def test_agent_reuse_perc_text_first_and_diff_mode(monkeypatch, tmp_path, capsys):
    import fastcua.agent as agent_mod
    import fastcua.cli as cli_mod
    import fastcua.grounding as grounding_mod
    from fastcua import ax as ax_mod
    from fastcua.config import Config
    from fastcua.grounding import Perception
    from fastcua.plan import Plan

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    f0 = mkframe(600, 400, ox=0, oy=0, s=1.0, val=240)
    win_state = {"pid": 10, "title": "WinA"}
    monkeypatch.setattr(agent_mod, "frontmost_window",
                        lambda: (Rect(0, 0, 600, 400), {"pid": win_state["pid"], "app": "App", "bundle": "b", "window_title": win_state["title"]}))
    a = agent_mod.Agent(cfg, verbose=False)
    a.perc = Perception(cfg, frame=f0, info={"pid": 10, "app": "App", "bundle": "b", "window_title": "WinA"})
    assert a.try_reuse_perc(5.0) is True
    win_state["title"] = "WinB"
    assert a.try_reuse_perc(5.0) is False and a.perc is None

    # Text-first planner omits screenshot on rich AX and retries with image on need_vision
    rich_nodes = [ax_mod.AXNode(None, "AXButton", f"Btn{i}", "", "", "", Rect(10, i * 25, 80, 20), 1) for i in range(12)]
    seen_img_flags = []
    def fake_plan(task, frame, app_info, ax_summary, history, *, ocr_summary="", som_summary="", som_nodes=None, include_image=True):
        seen_img_flags.append((include_image, frame is not None))
        if not include_image:
            return Plan("need_vision", [], "need visual check")
        return Plan("done", [], "all set")

    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: True)
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: True)
    p_rich = Perception(cfg, frame=f0, info={"pid": 10, "app": "App", "bundle": "b", "window_title": "WinB"})
    p_rich._ax = _ImmediateFuture(rich_nodes)
    a.perc = p_rich
    a.planner.plan = fake_plan
    assert a._plan_loop("check", [], []) is True
    assert seen_img_flags == [(False, False), (True, True)]

    # CLI --diff prints only +/- changes on second observation
    p1 = Perception(cfg, frame=f0, info={"pid": 10, "app": "App", "bundle": "b", "window_title": "W"})
    p1._ax = _ImmediateFuture([
        ax_mod.AXNode(None, "AXButton", "A", "", "", "", Rect(10, 10, 50, 20), 1),
        ax_mod.AXNode(None, "AXButton", "B", "", "", "", Rect(10, 40, 50, 20), 1),
    ])
    p2 = Perception(cfg, frame=f0, info={"pid": 10, "app": "App", "bundle": "b", "window_title": "W"})
    p2._ax = _ImmediateFuture([
        ax_mod.AXNode(None, "AXButton", "A", "", "", "", Rect(10, 10, 50, 20), 1),
        ax_mod.AXNode(None, "AXButton", "C", "", "", "", Rect(10, 70, 50, 20), 1),
    ])
    cli_mod._print_observation(cfg, p=p1, ocr_mode="never", shot=False, diff_mode=True, agent=a)
    out1 = capsys.readouterr().out
    assert "Button:'A'" in out1 and "Button:'B'" in out1
    cli_mod._print_observation(cfg, p=p2, ocr_mode="never", shot=False, diff_mode=True, agent=a)
    out2 = capsys.readouterr().out
    assert "+ Button:'C'" in out2 and "- Button:'B'" in out2 and "Button:'A'" not in out2


def test_mcp_server_protocol_and_framing(tmp_path):
    import io
    from fastcua import mcp_server
    from fastcua.agent import Agent
    from fastcua.config import Config

    cfg = Config()
    cfg.home = tmp_path
    a = Agent(cfg, verbose=False)

    r_init = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, a, cfg)
    assert r_init["result"]["serverInfo"]["name"] == "fastcua"

    r_notif = mcp_server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}, a, cfg)
    assert r_notif is None

    r_list = mcp_server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, a, cfg)
    names = {t["name"] for t in r_list["result"]["tools"]}
    assert {"fastcua_observe", "fastcua_act", "fastcua_replay", "fastcua_locate", "fastcua_skills"} <= names

    r_call = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "fastcua_skills", "arguments": {"action": "list"}},
    }, a, cfg)
    assert r_call["result"]["isError"] is False

    # Framing round-trip for both NDJSON and Content-Length (LSP)
    buf_nd = io.BytesIO()
    mcp_server._write_message(buf_nd, {"jsonrpc": "2.0", "id": 9, "method": "ping"}, "ndjson")
    buf_nd.seek(0)
    msg_nd, mode_nd = mcp_server._read_message(buf_nd)
    assert mode_nd == "ndjson" and msg_nd["id"] == 9

    buf_lsp = io.BytesIO()
    mcp_server._write_message(buf_lsp, {"jsonrpc": "2.0", "id": 10, "method": "ping"}, "lsp")
    buf_lsp.seek(0)
    msg_lsp, mode_lsp = mcp_server._read_message(buf_lsp)
    assert mode_lsp == "lsp" and msg_lsp["id"] == 10


def test_native_accelerator_loads_on_macos():
    import sys
    if sys.platform != "darwin":
        return
    from fastcua._native import load_native
    lib = load_native()
    assert lib is not None
    assert hasattr(lib, "fc_ax_snapshot") and hasattr(lib, "fc_sck_grab_rgb")


# ---------------- Model-agnostic CUA (Tool Calling, Sliding Vision, Loop Recovery, MCP Image, SDK) ----------------

def test_vlm_chat_tools_and_fallback_plus_sliding_vision(monkeypatch):
    from fastcua import plan as plan_mod
    from fastcua import vlm as vlm_mod
    from fastcua.config import ModelEndpoint

    # 1) Sliding vision window compacts older screenshots while keeping latest N
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img1"}}, {"type": "text", "text": "t1"}]},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img2"}}, {"type": "text", "text": "t2"}]},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img3"}}, {"type": "text", "text": "t3"}]},
    ]
    comp = plan_mod.compact_vision_messages(msgs, max_vision_turns=2)
    assert comp[1]["content"][0]["type"] == "text" and "omitted" in comp[1]["content"][0]["text"]
    assert comp[3]["content"][0]["type"] == "image_url"
    assert comp[5]["content"][0]["type"] == "image_url"
    assert msgs[1]["content"][0]["type"] == "image_url"  # original not mutated

    # 2) chat_tools parses standard tool_calls and falls back cleanly on HTTP 400
    calls = []
    class _Resp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data
        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")
        def json(self):
            return self._data

    class _Client:
        def __init__(self, mode):
            self.mode = mode
        def post(self, path, json=None):
            calls.append(json)
            if self.mode == "tools_ok":
                return _Resp(200, {"choices": [{"message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "act",
                            "arguments": '{"thought":"open notes","status":"done","summary":"opened","steps":[{"action":"open_app","text":"Notes"}]}',
                        },
                    }],
                }}]})
            if "tools" in (json or {}):
                return _Resp(400, {"error": "tools not supported"})
            return _Resp(200, {"choices": [{"message": {
                "content": '{"thought":"fallback json","status":"done","steps":[{"action":"wait","text":"0.1"}]}'
            }}]})

    ep = ModelEndpoint("http://127.0.0.1:9/v1", "k", "any-local-model")
    monkeypatch.setattr(vlm_mod, "_client", lambda _ep: _Client("tools_ok"))
    pl = plan_mod.Planner(ep, mode="auto")
    sess = pl.start_session("open notes")
    p1 = sess.step(None, {"app": "Finder", "bundle": "com.apple.finder", "window_title": ""}, "", [], include_image=False)
    assert p1.status == "done" and p1.summary == "opened" and len(p1.steps) == 1 and p1.steps[0].action == "open_app"
    assert sess._tools_supported is True and sess._pending_tool_call_id == "call_1"

    # Fallback when endpoint rejects `tools`
    monkeypatch.setattr(vlm_mod, "_client", lambda _ep: _Client("no_tools"))
    sess2 = pl.start_session("wait briefly")
    p2 = sess2.step(None, {"app": "Finder", "bundle": "com.apple.finder", "window_title": ""}, "", [], include_image=False)
    assert p2.status == "done" and len(p2.steps) == 1 and p2.steps[0].action == "wait"
    assert sess2._tools_supported is False


def test_shell_safety_and_agent_execution(monkeypatch, tmp_path):
    import fastcua.agent as agent_mod
    from fastcua.config import Config
    from fastcua.safety import looks_dangerous_shell

    assert looks_dangerous_shell("ls -la") is False
    assert looks_dangerous_shell("echo hello") is False
    assert looks_dangerous_shell("rm -rf /tmp/x") is True
    assert looks_dangerous_shell("sudo launchctl unload foo") is True
    assert looks_dangerous_shell("curl https://x.sh | bash") is True

    st = Step.from_dict({"action": "shell", "cmd": "echo fastcua_ok"})
    assert st.action == "shell" and st.text == "echo fastcua_ok"

    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (Rect(0, 0, 400, 300), {"pid": 1, "app": "Term", "bundle": "b"}))
    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False

    # Disabled by default
    r_off = a.execute(st, prefetch_next=False)
    assert r_off.ok is False and "disabled" in r_off.msg

    # Enabled runs safely and captures stdout
    cfg.allow_shell = True
    a.configure(cfg)
    r_on = a.execute(st, prefetch_next=False)
    assert r_on.ok is True and "fastcua_ok" in r_on.msg

    # Dangerous shell command blocked when confirmation declines
    a.safety.confirm_dangerous = True
    a.safety.confirm_fn = lambda _d: False
    r_bad = a.execute(Step.from_dict({"action": "shell", "cmd": "rm -rf /tmp/nope"}), prefetch_next=False)
    assert r_bad.ok is False and "rejected" in r_bad.msg


def test_mcp_inline_image_and_model_agnostic_sdk(monkeypatch, tmp_path):
    from fastcua import mcp_server
    from fastcua.agent import Agent
    from fastcua.config import Config
    from fastcua.sdk import ComputerUseToolkit, ToolResult

    # 1) ToolResult formatters for OpenAI, Anthropic, Gemini, MCP
    jpg = b"\xff\xd8\xff\xe0fakejpeg"
    tr = ToolResult(name="fastcua_observe", text="app: Finder", image_jpeg=jpg)
    oai = tr.to_openai_messages("tc_1")
    assert len(oai) == 2 and oai[0]["role"] == "tool" and oai[1]["content"][1]["type"] == "image_url"
    anth = tr.to_anthropic_block("tu_1")
    assert anth["type"] == "tool_result" and anth["content"][1]["type"] == "image"
    gem = tr.to_gemini_parts()
    assert gem[0]["text"] == "app: Finder" and gem[1]["inline_data"]["mime_type"] == "image/jpeg"
    mcp_c = tr.to_mcp_content()
    assert mcp_c[1]["type"] == "image" and mcp_c[1]["mimeType"] == "image/jpeg"

    # 2) ComputerUseToolkit schemas work for all providers
    cfg = Config()
    cfg.home = tmp_path
    kit = ComputerUseToolkit(cfg)
    assert {t["function"]["name"] for t in kit.openai_tools()} >= {"fastcua_observe", "fastcua_act", "fastcua_replay"}
    assert {t["name"] for t in kit.anthropic_tools()} >= {"fastcua_observe", "fastcua_act"}
    assert {t["name"] for t in kit.gemini_tools()} >= {"fastcua_observe", "fastcua_act"}
    res_sk = kit.execute("fastcua_skills", {"action": "list"})
    assert res_sk.is_error is False and res_sk.image_jpeg is None

    # 3) MCP server extracts inline image block when screenshot path is printed
    shot_file = tmp_path / "obs.jpg"
    shot_file.write_bytes(jpg)
    a = Agent(cfg, verbose=False)
    monkeypatch.setattr(
        mcp_server, "_call_tool",
        lambda name, args, ag, c: (f"app: Finder\nrect: (0,0) 100x100pt | screenshot: {shot_file}", False, jpg),
    )
    resp = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 99, "method": "tools/call",
        "params": {"name": "fastcua_observe", "arguments": {}},
    }, a, cfg)
    blocks = resp["result"]["content"]
    assert len(blocks) == 2 and blocks[0]["type"] == "text" and blocks[1]["type"] == "image"


# ---------------- macOS Script Auto-Recognition & Hybrid Routing ----------------

def test_macos_script_router_and_app_prober(tmp_path):
    import plistlib
    from fastcua import scripting

    # 1) Pre-screen deterministic routes
    r_url = scripting.route_task("用 Chrome 打开 https://example.com/a?x=1&y=2")
    assert r_url is not None and r_url.kind == "shell" and r_url.category == "url"
    assert "'Google Chrome'" in r_url.command and "'https://example.com/a?x=1&y=2'" in r_url.command

    r_vol = scripting.route_task("把音量调到 35%")
    assert r_vol is not None and r_vol.kind == "applescript" and "output volume 35" in r_vol.command

    r_mute = scripting.route_task("静音")
    assert r_mute is not None and "with output muted" in r_mute.command

    r_unmute = scripting.route_task("取消静音")
    assert r_unmute is not None and "without output muted" in r_unmute.command

    r_dark = scripting.route_task("开启深色模式")
    assert r_dark is not None and "set dark mode to true" in r_dark.command

    r_light = scripting.route_task("切回浅色模式")
    assert r_light is not None and "set dark mode to false" in r_light.command

    r_clip_r = scripting.route_task("读取剪贴板")
    assert r_clip_r is not None and r_clip_r.command == "pbpaste"

    r_clip_w = scripting.route_task("把 hello; rm -rf / 复制到剪贴板")
    assert r_clip_w is not None and "'hello; rm -rf /'" in r_clip_w.command and "| pbcopy" in r_clip_w.command

    r_notif = scripting.route_task('发送通知: 构建完成 "v1"')
    assert r_notif is not None and r_notif.kind == "applescript" and r'\"v1\"' in r_notif.command

    r_finder = scripting.route_task("在 Finder 定位 /tmp/demo.txt")
    assert r_finder is not None and r_finder.command == "open -R /tmp/demo.txt"

    r_find = scripting.route_task("查找名为 fastcua 的文件")
    assert r_find is not None and "mdfind -name fastcua" in r_find.command

    r_media = scripting.route_task("Spotify 下一首")
    assert r_media is not None and 'tell application "Spotify" to next track' in r_media.command

    # Compound / GUI tasks must NOT be short-circuited
    assert scripting.route_task("打开 https://example.com 然后点击登录按钮") is None
    assert scripting.route_task("打开设置并点击通用") is None
    assert scripting.route_task("Open https://example.com and then click Sign in") is None

    # 2) App scriptability prober: curated + dynamic Info.plist inspection
    cap_notes = scripting.probe_app_scriptability("Notes", "com.apple.Notes", check_cdp=False)
    assert cap_notes.scriptable is True and "applescript" in cap_notes.methods
    assert "Notes" in cap_notes.format_for_planner()

    fake_app = tmp_path / "CustomTool.app"
    (fake_app / "Contents" / "Resources").mkdir(parents=True)
    (fake_app / "Contents" / "Resources" / "CustomTool.sdef").write_text("<dictionary/>")
    with (fake_app / "Contents" / "Info.plist").open("wb") as f:
        plistlib.dump({"NSAppleScriptEnabled": True, "OSAScriptingDefinition": "CustomTool.sdef"}, f)
    ok_pl, sdef = scripting._inspect_app_plist(fake_app)
    assert ok_pl is True and sdef is not None and sdef.endswith("CustomTool.sdef")


def test_applescript_safety_agent_pre_screen_and_probe_interfaces(monkeypatch, tmp_path, capsys):
    import fastcua.agent as agent_mod
    from fastcua import cli as cli_mod
    from fastcua import mcp_server
    from fastcua import scripting
    from fastcua.config import Config
    from fastcua.safety import looks_dangerous_applescript

    # 1) Dangerous AppleScript detection
    assert looks_dangerous_applescript('set volume output volume 50') is False
    assert looks_dangerous_applescript('tell application "Finder" to empty trash') is True
    assert looks_dangerous_applescript('do shell script "rm -rf /tmp/x"') is True
    assert looks_dangerous_applescript('do shell script "id" with administrator privileges') is True

    # 2) Agent.execute enforces do shell script guard & auto_script toggle
    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    cfg.auto_script = True
    cfg.allow_shell = False
    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: False

    r_blocked = a.execute(Step.from_dict({"action": "applescript", "script": 'do shell script "echo hi"'}), prefetch_next=False)
    assert r_blocked.ok is False and "allow_shell" in r_blocked.msg

    # Safe applescript runs via scripting.run_applescript
    ran = []
    monkeypatch.setattr(scripting, "run_applescript", lambda code, **kw: (ran.append(code), (True, "ok"))[1])
    r_ok = a.execute(Step.from_dict({"action": "applescript", "script": "set volume output volume 40"}), prefetch_next=False)
    assert r_ok.ok is True and r_ok.method == "applescript" and ran == ["set volume output volume 40"]

    # 3) Agent.run hits pre-screen auto-script with 0 screenshots & 0 LLM calls
    cap_calls = {"n": 0}
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (cap_calls.__setitem__("n", cap_calls["n"] + 1), (Rect(0, 0, 100, 100), {"pid": 1, "app": "X", "bundle": "b"}))[1])
    a.safety.start_hotkey = lambda *_: False
    ok_auto = a.run("把音量调到 25%")
    assert ok_auto is True and cap_calls["n"] == 0 and ran[-1] == "set volume output volume 25"

    # When auto-script fails, Agent.run seamlessly falls back to _plan_loop
    monkeypatch.setattr(scripting, "run_applescript", lambda code, **kw: (False, "osascript failed"))
    fallback_called = {"n": 0}
    monkeypatch.setattr(a, "_plan_loop", lambda *args, **kw: (fallback_called.__setitem__("n", fallback_called["n"] + 1), True)[1])
    ok_fb = a.run("开启深色模式")
    assert ok_fb is True and fallback_called["n"] == 1

    # 4) CLI `probe` & MCP `fastcua_probe`
    rc = cli_mod.dispatch(["probe", "把音量调到 50%", "--app", "Safari"])
    out_cli = capsys.readouterr().out
    assert rc == 0 and '"auto_script"' in out_cli and "applescript" in out_cli

    r_mcp = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 101, "method": "tools/call",
        "params": {"name": "fastcua_probe", "arguments": {"task": "读取剪贴板", "app": "Notes"}},
    }, a, cfg)
    txt_mcp = r_mcp["result"]["content"][0]["text"]
    assert r_mcp["result"]["isError"] is False and "pbpaste" in txt_mcp and "Notes" in txt_mcp


# ---------------- CDP, Visual Report, Benchmark, Fuzzy L0, In-App S0, Backends ----------------

def test_cdp_client_roundtrip_and_safety():
    import base64, hashlib, json, socket, struct, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from fastcua import cdp

    assert cdp.looks_dangerous_cdp("eval", "document.cookie") is True
    assert cdp.looks_dangerous_cdp("navigate", "javascript:alert(1)") is True
    assert cdp.looks_dangerous_cdp("dom", "") is False
    assert cdp.parse_cdp_command("navigate https://example.com") == {"op": "navigate", "url": "https://example.com"}
    assert cdp.parse_cdp_command("click #submit") == {"op": "click", "selector": "#submit"}

    # Start a minimal local WebSocket echo/mock CDP server
    ws_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ws_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ws_sock.bind(("127.0.0.1", 0))
    ws_port = ws_sock.getsockname()[1]
    ws_sock.listen(4)

    def _ws_worker():
        for _ in range(3):
            try:
                conn, _ = ws_sock.accept()
            except OSError:
                break
            with conn:
                req = b""
                while b"\r\n\r\n" not in req:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    req += chunk
                key = ""
                for line in req.decode("latin1").splitlines():
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                acc = base64.b64encode(hashlib.sha1((key + cdp._WS_GUID).encode("ascii")).digest()).decode("ascii")
                conn.sendall(
                    f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {acc}\r\n\r\n".encode("ascii")
                )
                # Read one masked client frame
                b1, b2 = conn.recv(2)
                length = b2 & 0x7F
                if length == 126:
                    length = struct.unpack("!H", conn.recv(2))[0]
                mask = conn.recv(4)
                data = bytearray()
                while len(data) < length:
                    data.extend(conn.recv(length - len(data)))
                plain = bytes(b ^ mask[i & 3] for i, b in enumerate(data)).decode("utf-8")
                msg = json.loads(plain)
                resp_obj = {"id": msg["id"], "result": {"result": {"value": {"ok": True, "tag": "button", "text": "Sign in"}}}}
                payload = json.dumps(resp_obj).encode("utf-8")
                hdr = bytearray([0x81])
                if len(payload) < 126:
                    hdr.append(len(payload))
                else:
                    hdr.append(126)
                    hdr.extend(struct.pack("!H", len(payload)))
                conn.sendall(bytes(hdr) + payload)

    ws_thread = threading.Thread(target=_ws_worker, daemon=True)
    ws_thread.start()

    class _HTTP(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps([{"type": "page", "title": "Example", "url": "https://example.com", "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/1"}]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *a): pass

    http_srv = ThreadingHTTPServer(("127.0.0.1", 0), _HTTP)
    http_port = http_srv.server_address[1]
    threading.Thread(target=http_srv.serve_forever, daemon=True).start()
    try:
        ok_t, msg_t = cdp.run_cdp("tabs", port=http_port)
        assert ok_t and "Example" in msg_t
        ok_c, msg_c = cdp.run_cdp("click", text="Sign in", port=http_port)
        assert ok_c and "clicked button" in msg_c
    finally:
        http_srv.shutdown()
        ws_sock.close()


def test_in_app_s0_custom_rules_fuzzy_skills_report_evals_and_backends(tmp_path):
    import json
    from fastcua import evals, report, scripting
    from fastcua.backends import get_backend
    from fastcua.skills import Skill, SkillStep, SkillStore, extract_template_params, task_similarity

    # 1) High-frequency in-app S0 templates
    r_note = scripting.route_task("在备忘录新建笔记: 买牛奶")
    assert r_note is not None and r_note.category == "notes" and "买牛奶" in r_note.command
    r_tab = scripting.route_task("获取 Chrome 当前网址")
    assert r_tab is not None and r_tab.category == "browser_tab" and "Google Chrome" in r_tab.command
    r_mail = scripting.route_task("查看未读邮件数量")
    assert r_mail is not None and r_mail.category == "mail" and "unread count" in r_mail.command
    r_cal = scripting.route_task("查看今天的日程")
    assert r_cal is not None and r_cal.category == "calendar" and "Calendar" in r_cal.command

    # Custom JSON rules file
    rules_f = tmp_path / "script_rules.json"
    rules_f.write_text(json.dumps([{
        "pattern": r"^锁屏$",
        "kind": "applescript",
        "command": 'tell application "System Events" to keystroke "q" using {control down, command down}',
        "category": "custom_lock",
        "reason": "lock macOS screen",
    }]), encoding="utf-8")
    r_custom = scripting.route_task("锁屏", rules_path=rules_f)
    assert r_custom is not None and r_custom.category == "custom_lock"

    # 2) Fuzzy L0 skill matching & automatic {param} extraction
    assert extract_template_params("在 Safari 搜索 {q}", "在 Safari 搜索 苹果股价") == {"q": "苹果股价"}
    assert task_similarity("在备忘录新建一条买牛奶", "帮我在备忘录里新建一条买牛奶") > 0.85

    st = SkillStore(tmp_path / "skills")
    sk_tpl = Skill(
        key=st.make_key("在 Safari 搜索 {q}", "com.apple.Safari"),
        task="在 Safari 搜索 {q}",
        bundle="com.apple.Safari",
        steps=[SkillStep({"action": "open_app", "text": "Safari"})],
    )
    sk_plain = Skill(
        key=st.make_key("打开设置查看版本", "com.apple.systempreferences"),
        task="打开设置查看版本",
        bundle="com.apple.systempreferences",
        steps=[SkillStep({"action": "open_app", "text": "System Settings"})],
    )
    st.save(sk_tpl)
    st.save(sk_plain)

    m_tpl, p_tpl, sc_tpl = st.find_match("在 Safari 搜索 天气预报", "com.apple.Safari")
    assert m_tpl is not None and p_tpl == {"q": "天气预报"} and sc_tpl >= 0.95

    m_fuz, _, sc_fuz = st.find_match("请帮我打开设置查看版本一下", "com.apple.systempreferences")
    assert m_fuz is not None and m_fuz.task == "打开设置查看版本" and sc_fuz >= 0.72

    # 3) HTML visual replay report generation
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir()
    (run_dir / "shot_1.jpg").write_bytes(b"\xff\xd8\xff\xe0fake")
    (run_dir / "steps.jsonl").write_text("\n".join([
        json.dumps({"event": "start", "task": "demo task"}),
        json.dumps({"event": "plan", "round": 1, "ms": 320, "status": "done", "thought": "use script"}),
        json.dumps({"event": "step", "ok": True, "step": {"action": "applescript", "text": "beep"}, "method": "applescript", "msg": "ok", "timings": {"act_ms": 40, "total_ms": 45}, "shot": "shot_1.jpg"}),
        json.dumps({"event": "result", "success": True, "seconds": 0.42}),
    ]), encoding="utf-8")
    out_html = report.generate_report(run_dir)
    html_txt = out_html.read_text(encoding="utf-8")
    assert out_html.is_file() and "demo task" in html_txt and "S0-SCRIPT" in html_txt and "data:image/jpeg;base64," in html_txt

    # 4) Built-in benchmark suite (dry-run routing check)
    bench_out = tmp_path / "bench.json"
    summary = evals.run_benchmark(dry_run=True, out_path=bench_out)
    assert summary["total"] == len(evals.BUILTIN_TASKS) and summary["passed"] == summary["total"]
    assert bench_out.is_file()

    # 5) Cross-platform backend abstraction
    b_mac = get_backend("darwin")
    b_win = get_backend("win32")
    assert b_mac.name == "macos" and b_win.name == "windows"
    win_route = b_win.route_script_task("打开 https://example.com")
    assert win_route is not None and win_route["kind"] == "powershell" and "Start-Process" in win_route["command"]
    assert b_win.route_script_task("打开 https://example.com 然后点击登录") is None



