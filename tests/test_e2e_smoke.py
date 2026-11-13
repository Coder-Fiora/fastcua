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
