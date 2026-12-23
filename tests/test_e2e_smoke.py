"""End-to-end smoke test on a synthetic screen (no permissions / no real input / no LLM needed).

Simulated app: a window with a "保存文件" button; clicking it shows "已保存".
Run 1: mocked L2 planner -> L1 OCR grounding -> mouse click -> frame-diff wait -> verify -> skill saved.
Run 2: same task -> L0 replay, planner must NOT be called.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import fastcua.agent as agent_mod
import fastcua.grounding as grounding_mod
from fastcua.config import Config
from fastcua.geometry import Frame, Rect
from fastcua.plan import Plan, Step

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
WIN = Rect(200, 100, 600, 350)  # window in screen points
SCALE = 2.0


class FakeApp:
    def __init__(self):
        self.saved = False
        self.clicks = []

    def render(self) -> Frame:
        img = Image.new("RGB", (int(WIN.w * SCALE), int(WIN.h * SCALE)), "white")
        d = ImageDraw.Draw(img)
        f = ImageFont.truetype(FONT, 40)
        d.text((40, 30), "Document Editor", fill="black", font=f)
        d.rectangle((800, 560, 1100, 640), outline="black", width=3)
        d.text((850, 575), "保存文件", fill="black", font=f)
        if self.saved:
            d.text((40, 300), "已保存", fill="green", font=f)
        return Frame(np.array(img), WIN.x, WIN.y, SCALE)

    def screen(self, region=None) -> Frame:
        return self.render()

    def click(self, x, y, button="left", count=1):
        self.clicks.append((x, y))
        # button in screen points: px(800..1100, 560..640)/2 + origin
        if 200 + 400 <= x <= 200 + 550 and 100 + 280 <= y <= 100 + 320:
            self.saved = True


def run_case(app: FakeApp, planner_calls: list, tmp_home):
    cfg = Config()
    cfg.home = tmp_home
    cfg.save_screenshots = False
    cfg.change_timeout_s = 0.3
    cfg.settle_ms = 30
    info = {"pid": 1, "app": "FakeEditor", "bundle": "com.example.fake", "window_title": "doc"}

    grounding_mod.capture_active_window = lambda: (app.render(), dict(info))
    agent_mod.capture = app.screen
    agent_mod.monitors = lambda: [Rect(0, 0, 1680, 1050)]
    agent_mod.virtual_screen = lambda: Rect(0, 0, 1680, 1050)
    grounding_mod.ax.is_trusted = lambda prompt=False: False
    agent_mod.ax.is_trusted = lambda prompt=False: False

    a = agent_mod.Agent(cfg, verbose=True)
    a.safety.check = lambda: None
    a.safety.start_hotkey = lambda *_: False
    a.input.click = app.click

    def fake_plan(task, frame, app_info, ax_summary, history):
        planner_calls.append(task)
        return Plan("done", [Step("click", label="保存文件", target="save button",
                                  expect={"type": "text_appears", "value": "已保存"})], "click save")
    a.planner.plan = fake_plan
    return a.run("保存当前文档")


def test_e2e_l2_then_l0(tmp_path):
    calls = []
    app = FakeApp()
    assert run_case(app, calls, tmp_path)
    assert app.saved and len(calls) == 1
    x, y = app.clicks[-1]
    assert abs(x - (200 + 475)) < 15 and abs(y - (100 + 300)) < 10  # clicked button center

    app2 = FakeApp()
    calls2 = []
    assert run_case(app2, calls2, tmp_path)
    assert app2.saved
    assert calls2 == [], "L0 replay should not call the planner"


def test_steps_without_planner_and_cross_bundle_replay(tmp_path):
    from fastcua.cli import _load_steps
    app = FakeApp()
    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    cfg.change_timeout_s = 0.3
    cfg.settle_ms = 30
    info = {"pid": 1, "app": "Terminal", "bundle": "com.apple.Terminal", "window_title": "sh"}

    grounding_mod.capture_active_window = lambda: (app.render(), dict(info))
    agent_mod.capture = app.screen
    agent_mod.monitors = lambda: [Rect(0, 0, 1680, 1050)]
    agent_mod.virtual_screen = lambda: Rect(0, 0, 1680, 1050)
    grounding_mod.ax.is_trusted = lambda prompt=False: False
    agent_mod.ax.is_trusted = lambda prompt=False: False

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: None
    a.safety.start_hotkey = lambda *_: False
    a.input.click = app.click

    steps = _load_steps('[{"action":"wait","text":"0.01"},{"action":"click","label":"保存文件","expect":{"type":"text_appears","value":"已保存"}}]')
    # make first step open_app-like for cross-bundle test via SkillStore directly
    assert a.run("保存当前文档 q=test", params={"q": "test"}, steps=steps)
    assert app.saved

    # verify replay_only works when starting bundle matches
    app2 = FakeApp()
    a2 = agent_mod.Agent(cfg, verbose=False)
    a2.safety.check = lambda: None
    a2.safety.start_hotkey = lambda *_: False
    a2.input.click = app2.click
    assert a2.run("保存当前文档 q=other", params={"q": "other"}, replay_only=True)
    assert app2.saved


def test_planner_receives_ocr_som_and_replays_l0(monkeypatch, tmp_path):
    import json, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from fastcua.ax import AXNode

    app = FakeApp()
    reqs = []
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            reqs.append(json.loads(self.rfile.read(n)))
            reply = json.dumps({
                "thought": "click unlabeled icon then save",
                "status": "done",
                "steps": [
                    {"action": "click", "som": 1, "expect": {"type": "none"}},
                    {"action": "click", "label": "保存文件", "expect": {"type": "text_appears", "value": "已保存"}},
                ],
            })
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
        cfg = Config()
        cfg.home = tmp_path
        cfg.save_screenshots = False
        cfg.change_timeout_s = 0.3
        cfg.settle_ms = 30
        cfg.planner.base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        cfg.planner.model = "gpt-test"

        info = {"pid": 1, "app": "FakeEditor", "bundle": "com.example.fake", "window_title": "doc"}
        ax_nodes = [AXNode(None, "AXButton", "", "", "", "", Rect(WIN.x + 20, WIN.y + 15, 24, 24), 1)]

        monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: (app.render(), dict(info)))
        monkeypatch.setattr(agent_mod, "capture", app.screen)
        monkeypatch.setattr(agent_mod, "monitors", lambda: [Rect(0, 0, 1680, 1050)])
        monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1680, 1050))
        monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: True)
        monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: True)
        monkeypatch.setattr(grounding_mod.ax, "snapshot", lambda *a, **kw: list(ax_nodes))
        monkeypatch.setattr(agent_mod.ax, "snapshot", lambda *a, **kw: list(ax_nodes))

        a = agent_mod.Agent(cfg, verbose=False)
        a.safety.check = lambda: None
        a.safety.start_hotkey = lambda *_: False
        a.input.click = app.click
        assert a.run("save file with som")
        assert app.saved and len(reqs) == 1
        prompt_txt = reqs[0]["messages"][-1]["content"][1]["text"]
        assert "Numbered controls" in prompt_txt and "[#1] Button" in prompt_txt
        assert "OCR text lines" in prompt_txt and "保存文件" in prompt_txt
    finally:
        srv.shutdown()


def test_drag_move_triple_click_and_scroll_x_e2e(monkeypatch, tmp_path):
    cfg = Config()
    cfg.home = tmp_path
    cfg.save_screenshots = False
    cfg.change_timeout_s = 0.25
    cfg.settle_ms = 25

    state = {"hovered": False, "slider": 10, "tripled": False, "panned": False}
    info = {"pid": 2, "app": "CanvasLab", "bundle": "com.example.canvas", "window_title": "Canvas"}

    def render_app() -> Frame:
        fnt = ImageFont.truetype(FONT, 24)
        img = Image.new("RGB", (int(WIN.w), int(WIN.h)), "white")
        d = ImageDraw.Draw(img)
        if state["hovered"]:
            d.text((40, 40), "已悬停", fill="black", font=fnt)
        if state["tripled"]:
            d.text((40, 120), "三击完成", fill="black", font=fnt)
        d.text((40, 200), f"滑块={state['slider']}", fill="black", font=fnt)
        if state["panned"]:
            d.text((40, 280), "横向已滚动", fill="black", font=fnt)
        return Frame(np.array(img), WIN.x, WIN.y, 1.0)

    def render_screen(region=None):
        f = render_app()
        return f if region is None else f

    monkeypatch.setattr(grounding_mod, "capture_active_window", lambda: (render_app(), dict(info)))
    monkeypatch.setattr(agent_mod, "capture", render_screen)
    monkeypatch.setattr(agent_mod, "monitors", lambda: [Rect(0, 0, 1680, 1050)])
    monkeypatch.setattr(agent_mod, "virtual_screen", lambda: Rect(0, 0, 1680, 1050))
    monkeypatch.setattr(agent_mod, "frontmost_window", lambda: (WIN, dict(info)))
    monkeypatch.setattr(grounding_mod.ax, "is_trusted", lambda prompt=False: False)
    monkeypatch.setattr(agent_mod.ax, "is_trusted", lambda prompt=False: False)

    a = agent_mod.Agent(cfg, verbose=False)
    a.safety.check = lambda: None
    a.safety.start_hotkey = lambda *_: False
    a.input.move = lambda x, y: state.__setitem__("hovered", True)
    a.input.click = lambda x, y, btn="left", count=1: state.__setitem__("tripled", count == 3)
    a.input.drag = lambda x1, y1, x2, y2, duration_ms=180.0: state.__setitem__("slider", 80 if x2 > x1 + 50 else 10)
    a.input.scroll = lambda x, y, dy=-5, dx=0: state.__setitem__("panned", dx < 0 and dy == 0)

    steps = [
        Step.from_dict({"action": "move", "rel": [0.2, 0.2], "expect": {"type": "text_appears", "value": "已悬停"}}),
        Step.from_dict({"action": "triple_click", "rel": [0.3, 0.4], "expect": {"type": "text_appears", "value": "三击完成"}}),
        Step.from_dict({"action": "drag", "rel": [0.2, 0.6], "dx": 120, "dy": 0, "expect": {"type": "text_appears", "value": "滑块=80"}}),
        Step.from_dict({"action": "scroll", "scroll_x": -5, "expect": {"type": "text_appears", "value": "横向已滚动"}}),
    ]
    assert a.run("complex interactions", steps=steps)
    assert all(state.values())

    state.update({"hovered": False, "slider": 10, "tripled": False, "panned": False})
    assert a.run("complex interactions", replay_only=True)
    assert all(state.values())
