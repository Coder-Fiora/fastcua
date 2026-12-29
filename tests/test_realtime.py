"""Unit tests for pure-vision high-frequency RIL parser, SSE streaming, AOT compaction, and RealtimeEngine."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from fastcua.config import Config, ModelEndpoint
from fastcua.geometry import Frame
from fastcua.realtime import RealtimeContext, RealtimeEngine
from fastcua.ril import RILAction, RILStreamParser, RILTypeDelta, parse_ril, to_screen_xy


def _fake_frame(w: int = 800, h: int = 600, ox: float = 100.0, oy: float = 50.0, scale: float = 2.0, val: int = 128) -> Frame:
    img = np.full((h, w, 3), val, dtype=np.uint8)
    return Frame(img, ox, oy, scale)


class _DummySafety:
    def __init__(self, approve_result: bool = True):
        self.checks = 0
        self.injects = 0
        self.approvals: list[tuple[str, bool]] = []
        self._approve_result = approve_result

    def start_hotkey(self) -> bool:
        return False

    def stop(self) -> None:
        pass

    def check(self) -> bool:
        self.checks += 1
        return False

    def note_inject(self) -> None:
        self.injects += 1

    def approve(self, desc: str, dangerous: bool) -> bool:
        self.approvals.append((desc, dangerous))
        return self._approve_result if dangerous else True


class _DummyInput:
    def __init__(self):
        self.hold = 0.012
        self.events: list[tuple] = []

    def move(self, x: float, y: float) -> None:
        self.events.append(("move", round(x, 1), round(y, 1)))

    def click(self, x: float, y: float, button: str = "left", count: int = 1) -> None:
        self.events.append(("click", round(x, 1), round(y, 1), button, count))

    def drag(self, x1: float, y1: float, x2: float, y2: float, duration_ms: float = 180.0, steps: int = 12) -> None:
        self.events.append(("drag", round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(duration_ms, 1)))

    def hotkey(self, *keys: str) -> None:
        self.events.append(("hotkey", tuple(keys)))

    def scroll(self, x: float, y: float, dy: int = -5, dx: int = 0) -> None:
        self.events.append(("scroll", round(x, 1), round(y, 1), dy, dx))

    def type_unicode(self, text: str, chunk: int = 1) -> None:
        self.events.append(("type_delta", text))

    def type_text(self, text: str, paste_threshold: int = 24) -> str:
        self.events.append(("type_text", text))
        return "unicode"


def test_parse_ril_all_actions():
    raw = (
        '«click!500,250»«dclick!100,200»«rclick!300,400»«move!10,20»'
        '«drag!100,100,400,500,120»«type!"Hi \\"world\\"\\n"»'
        '«key!cmd+shift+s»«scroll!500,500,-8,2»«wait!0.05»«noop!»«done!"all set"»'
    )
    acts = parse_ril(raw)
    assert [a.op for a in acts] == [
        "click", "dclick", "rclick", "move", "drag", "type", "key", "scroll", "wait", "noop", "done"
    ]
    assert acts[0].coords == (500.0, 250.0)
    assert acts[4].coords == (100.0, 100.0, 400.0, 500.0)
    assert acts[4].duration == 120.0
    assert acts[5].text == 'Hi "world"\n'
    assert acts[5].streamed is True
    assert acts[6].keys == ("cmd", "shift", "s")
    assert acts[7].coords == (500.0, 500.0)
    assert acts[7].scroll == (-8, 2)
    assert acts[8].duration == 0.05
    assert acts[10].text == "all set"


def test_ril_stream_parser_live_typing_and_ascii_fallback():
    parser = RILStreamParser()
    streamed_chars: list[str] = []
    actions: list[RILAction] = []

    # Feed token-by-token (including split tokens and ASCII <<...>> fallback)
    chunks = ["«cl", "ick!2", "50,500»", '«type!"Hel', 'lo ', 'Wor', 'ld!"»', "<<key!ret", "urn>>", "<<done!>>"]
    for i, ch in enumerate(chunks):
        evts = parser.feed(ch)
        for ev in evts:
            if isinstance(ev, RILTypeDelta):
                streamed_chars.append(ev.text)
            elif isinstance(ev, RILAction):
                actions.append(ev)
        # Verify click fired on chunk 2 BEFORE type even started
        if i == 2:
            assert len(actions) == 1 and actions[0].op == "click"
        # Verify typing started streaming BEFORE closing quote arrived on chunk 6
        if i == 4:
            assert "".join(streamed_chars) == "Hello "
            assert len(actions) == 1

    actions.extend(e for e in parser.finish() if isinstance(e, RILAction))
    assert "".join(streamed_chars) == "Hello World!"
    assert [a.op for a in actions] == ["click", "type", "key", "done"]
    assert actions[1].streamed is True
    assert actions[2].keys == ("return",)


def test_to_screen_xy_modes():
    fr = _fake_frame(w=800, h=600, ox=100.0, oy=50.0, scale=2.0)
    # Frame covers screen points x: 100..500 (w=400pt), y: 50..350 (h=300pt)
    assert to_screen_xy(500, 500, fr, "rel1000") == (300.0, 200.0)
    assert to_screen_xy(400, 300, fr, "abs") == (300.0, 200.0)
    assert to_screen_xy(0.5, 0.5, fr, "rel1") == (300.0, 200.0)
    assert to_screen_xy(1200, 500, fr, "rel1000") is None


def test_aot_realtime_context_compaction():
    # Use a synthetic frame with pure-bytes fake image_part to avoid cv2 dependency if absent
    import fastcua.vlm as vlm_mod
    orig_img_part = vlm_mod.image_part

    def _fake_img_part(fr: Frame, quality: int = 80) -> dict:
        return {"type": "image_url", "image_url": {"url": f"fake://{fr.width}x{fr.height}@q{quality}"}}

    vlm_mod.image_part = _fake_img_part
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ctx = RealtimeContext(
                "play aim trainer",
                full_turns=2,
                history_turns=1,
                history_side=320,
                pool=pool,
            )
            for i in range(1, 5):
                # 640x480 frame -> compacted to 320x240 if cv2 available, or resized
                fr = Frame(np.zeros((160, 200, 3), dtype=np.uint8), 0, 0, 1.0)
                ctx.add_user_frame(fr, _fake_img_part(fr, 72), f"turn={i}")
                ctx.set_assistant_reply(f"«click!{i*100},{i*100}»")

            msgs = ctx.build_messages()
            # 3 header msgs + 4 * 2 turn msgs = 11
            assert len(msgs) == 11
            # Turn 1 (index 3): oldest -> image omitted (string content)
            assert isinstance(msgs[3]["content"], str)
            assert "[earlier frame omitted]" in msgs[3]["content"]
            # Turn 2 (index 5): history turn -> compacted image (q60)
            assert isinstance(msgs[5]["content"], list)
            assert "@q60" in msgs[5]["content"][0]["image_url"]["url"]
            # Turns 3 & 4 (indices 7, 9): full-res turns (q72)
            assert "@q72" in msgs[7]["content"][0]["image_url"]["url"]
            assert "@q72" in msgs[9]["content"][0]["image_url"]["url"]
    finally:
        vlm_mod.image_part = orig_img_part


def test_realtime_engine_streaming_aim_trainer_loop():
    import fastcua.vlm as vlm_mod
    orig_img_part = vlm_mod.image_part
    vlm_mod.image_part = lambda fr, quality=80: {"type": "image_url", "image_url": {"url": f"fake://{fr.width}x{fr.height}"}}

    try:
        with tempfile.TemporaryDirectory() as td:
            cfg = Config(home=Path(td), save_screenshots=False)
            cfg.realtime_max_side = 1024
            cfg.realtime_click_hold_ms = 5.0
            cfg.realtime_history_turns = 0  # avoid cv2 resize in minimal test env

            inp = _DummyInput()
            safety = _DummySafety()
            turn_calls: list[list[dict]] = []

            # Simulate 3 turns:
            # Turn 1: click target 1
            # Turn 2: stream-type a name + hit return
            # Turn 3: click target 2 + done
            responses = [
                ["«click!500,500»"],
                ['«type!"Ac', 'e"»', "«key!return»"],
                ["«click!250,750»", '«done!"30/30 hits"»'],
            ]
            frame_vals = [10, 80, 200]
            call_idx = {"n": 0}

            def _cap():
                v = frame_vals[min(call_idx["n"], len(frame_vals) - 1)]
                return _fake_frame(w=800, h=600, ox=100.0, oy=50.0, scale=2.0, val=v), {"app": "Chrome"}

            def _stream(msgs: list[dict]):
                i = call_idx["n"]
                call_idx["n"] += 1
                turn_calls.append(msgs)
                for chunk in responses[i]:
                    yield chunk

            eng = RealtimeEngine(cfg, inp=inp, safety=safety, stream_fn=_stream, capture_fn=_cap, verbose=False)
            res = eng.run("click all blue targets", max_turns=10)

            assert res.ok is True
            assert res.turns == 3
            assert res.summary == "30/30 hits"
            assert len(res.metrics) == 3

            # Verify exact coordinate mapping (Frame: ox=100, oy=50, w=400pt, h=300pt)
            # (500, 500) -> (300.0, 200.0); (250, 750) -> (200.0, 275.0)
            assert ("click", 300.0, 200.0, "left", 1) in inp.events
            assert ("type_delta", "A") in inp.events
            assert ("type_delta", "c") in inp.events
            assert ("type_delta", "e") in inp.events
            assert ("hotkey", ("return",)) in inp.events
            assert ("click", 200.0, 275.0, "left", 1) in inp.events

            # Verify behavior prompting metadata includes dt=<ms>ms
            turn2_text = turn_calls[1][-1]["content"][1]["text"]
            assert "dt=" in turn2_text and "changed=yes" in turn2_text
    finally:
        vlm_mod.image_part = orig_img_part


def test_vlm_chat_stream_sse_parsing():
    import httpx
    from fastcua import vlm

    sse_body = (
        'data: {"choices":[{"delta":{"content":"«click!"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"511,413»"}}]}\n\n'
        'data: [DONE]\n\n'
    ).encode("utf-8")

    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)
    )
    ep = ModelEndpoint("http://mock-vlm.local/v1", "test-key", "qwen4")
    key = f"{ep.base_url}|{ep.api_key}"
    vlm._clients[key] = httpx.Client(base_url=ep.base_url, transport=transport)
    try:
        chunks = list(vlm.chat_stream(ep, [{"role": "user", "content": "go"}]))
        assert chunks == ["«click!", "511,413»"]
    finally:
        vlm._clients.pop(key, None)


def test_ril_extra_brackets_and_stream_newlines_and_report():
    import fastcua.vlm as vlm_mod
    from fastcua import report

    # 1. Extra leading '<' tolerance
    acts = parse_ril("<<<click!123,456>>")
    assert len(acts) == 1 and acts[0].op == "click" and acts[0].coords == (123.0, 456.0)

    # 2. Streamed newline/tab routing + HTML report rendering of realtime_turn events
    orig_img_part = vlm_mod.image_part
    vlm_mod.image_part = lambda fr, quality=80: {"type": "image_url", "image_url": {"url": "fake://img"}}
    try:
        with tempfile.TemporaryDirectory() as td:
            cfg = Config(home=Path(td), save_screenshots=False)
            cfg.realtime_history_turns = 0
            inp = _DummyInput()
            safety = _DummySafety()
            eng = RealtimeEngine(
                cfg,
                inp=inp,
                safety=safety,
                stream_fn=lambda _m: iter(['«type!"a\\nb\\tc"»«done!"typed"»']),
                capture_fn=lambda: (_fake_frame(), {"app": "Notes"}),
                verbose=False,
            )
            res = eng.run("type multiline", max_turns=3)
            assert res.ok is True
            assert ("type_delta", "a") in inp.events
            assert ("hotkey", ("return",)) in inp.events
            assert ("type_delta", "b") in inp.events
            assert ("hotkey", ("tab",)) in inp.events
            assert ("type_delta", "c") in inp.events

            # Verify fastcua report renders realtime_turn cards cleanly
            run_dir = report.latest_run_dir(cfg.runs_dir)
            assert run_dir is not None
            html_path = report.generate_report(run_dir)
            html_txt = html_path.read_text("utf-8")
            assert "REALTIME-RIL" in html_txt
            assert "Realtime Turns:" in html_txt
    finally:
        vlm_mod.image_part = orig_img_part


if __name__ == "__main__":
    test_parse_ril_all_actions()
    test_ril_stream_parser_live_typing_and_ascii_fallback()
    test_to_screen_xy_modes()
    test_aot_realtime_context_compaction()
    test_realtime_engine_streaming_aim_trainer_loop()
    test_vlm_chat_stream_sse_parsing()
    test_ril_extra_brackets_and_stream_newlines_and_report()
    print("ALL REALTIME TESTS PASSED")
