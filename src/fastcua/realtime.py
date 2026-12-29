"""Pure-vision high-frequency Computer Use loop for unfamiliar UI, Canvas, games, and Aim Trainer.

Bypasses AX tree traversal, Vision OCR, AppleScript probing, and post-action settle waits:
  1. Compact RIL output protocol (~6-9 tokens per click vs ~50-80 JSON/tool tokens)
  2. Token-by-token SSE streaming + live streaming action execution (type while generating)
  3. Ahead-of-Time (AOT) background compaction of older screenshots to low-res thumbnails
  4. Background ScreenCaptureKit (60 FPS) + fast frame-diff change detection
  5. Behavior prompting with elapsed `dt=<ms>ms` since the previous action
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Callable, Iterator

import numpy as np

from . import vlm
from .actions import Input
from .capture import (
    ScreenLockedError,
    capture,
    capture_active_window,
    capture_fast_thumb,
    start_sck,
    virtual_screen,
)
from .config import Config
from .geometry import Frame, Rect
from .ril import RILAction, RILStreamParser, RILTypeDelta, build_ril_system_prompt, to_screen_xy
from .safety import Aborted, Safety
from .stability import diff, thumb
from .telemetry import RunLog


@dataclass
class RealtimeTurnMetrics:
    turn: int
    capture_ms: float = 0.0
    encode_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    act_ms: float = 0.0
    total_ms: float = 0.0
    changed: bool = True
    actions: list[str] = field(default_factory=list)
    raw: str = ""


@dataclass
class RealtimeResult:
    ok: bool
    turns: int
    elapsed_s: float
    summary: str = ""
    metrics: list[RealtimeTurnMetrics] = field(default_factory=list)


@dataclass
class _TurnImage:
    """Holds the full-res wire part and a background-computed low-res AOT compacted part."""
    full_part: dict
    compact_future: Future[dict] | None = None
    compact_part: dict | None = None

    def get_compact(self) -> dict:
        if self.compact_part is not None:
            return self.compact_part
        if self.compact_future is not None:
            try:
                self.compact_part = self.compact_future.result(timeout=0.5)
                return self.compact_part
            except Exception:
                pass
        return self.full_part


class RealtimeContext:
    """Multi-turn message history with Ahead-of-Time (AOT) low-res frame compaction.

    - Latest `full_turns` user turns keep full `realtime_max_side` images.
    - Next `history_turns` older turns automatically swap to pre-compacted `realtime_history_side`
      thumbnails (computed in background while GPU/network is busy -> ~0 ms stall).
    - Even older turns omit image payloads completely.
    """

    def __init__(
        self,
        task: str,
        *,
        coord_mode: str = "rel1000",
        full_turns: int = 2,
        history_turns: int = 2,
        history_side: int = 320,
        pool: ThreadPoolExecutor | None = None,
    ) -> None:
        self.task = task
        self.full_turns = max(1, int(full_turns))
        self.history_turns = max(0, int(history_turns))
        self.history_side = max(96, int(history_side))
        self._pool = pool
        self._sys_msg = {"role": "system", "content": build_ril_system_prompt(coord_mode)}
        self._task_msg = {"role": "user", "content": f"TASK: {task}\nAct immediately on each frame."}
        self._ready_msg = {"role": "assistant", "content": "«noop!»"}
        # Each entry: (text_meta, _TurnImage, assistant_reply_or_None)
        self._turns: list[tuple[str, _TurnImage, str | None]] = []

    def _schedule_compact(self, frame: Frame) -> Future[dict] | None:
        if self.history_turns <= 0 or self._pool is None:
            return None

        def _make_lowres(fr: Frame = frame, side: int = self.history_side) -> dict:
            low = fr.resized(side)
            return vlm.image_part(low, quality=60)

        return self._pool.submit(_make_lowres)

    def add_user_frame(self, frame: Frame, full_part: dict, meta_text: str) -> None:
        ti = _TurnImage(full_part=full_part, compact_future=self._schedule_compact(frame))
        self._turns.append((meta_text, ti, None))

    def set_assistant_reply(self, reply: str) -> None:
        if not self._turns:
            return
        meta, ti, _ = self._turns[-1]
        self._turns[-1] = (meta, ti, reply)

    def build_messages(self) -> list[dict]:
        msgs: list[dict] = [self._sys_msg, self._task_msg, self._ready_msg]
        n = len(self._turns)
        full_start = max(0, n - self.full_turns)
        hist_start = max(0, full_start - self.history_turns)

        for idx, (meta, ti, reply) in enumerate(self._turns):
            if idx >= full_start:
                content: list[dict] | str = [ti.full_part, {"type": "text", "text": meta}]
            elif idx >= hist_start:
                content = [ti.get_compact(), {"type": "text", "text": meta}]
            else:
                content = f"[earlier frame omitted] {meta}"
            msgs.append({"role": "user", "content": content})
            if reply is not None:
                msgs.append({"role": "assistant", "content": reply})
        return msgs


def _is_dangerous_hotkey(keys: tuple[str, ...]) -> bool:
    s = {k.lower() for k in keys}
    if "cmd" in s or "command" in s:
        if "q" in s and len(s) == 2:
            return True
        if ("backspace" in s or "delete" in s) and ("shift" in s):
            return True  # Empty Trash
    return False


def _fast_resize(frame: Frame, max_side: int) -> Frame:
    """Fast INTER_LINEAR downscale (~4x faster than INTER_AREA on Retina frames) preserving coordinate mapping."""
    h, w = frame.image.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return frame
    import cv2
    f = max_side / s
    nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
    img = cv2.resize(frame.image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return Frame(img, frame.origin_x, frame.origin_y, frame.px_per_pt * (nw / w), frame.ts, frame.scale_y * (nh / h))


class RealtimeEngine:
    """Zero-AX / Zero-OCR streaming pure-vision Computer Use engine."""

    def __init__(
        self,
        cfg: Config,
        *,
        inp: Input | None = None,
        safety: Safety | None = None,
        stream_fn: Callable[[list[dict]], Iterator[str]] | None = None,
        capture_fn: Callable[[], tuple[Frame, dict]] | None = None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.safety = safety or Safety(cfg.failsafe_corner, cfg.pause_on_user_input, cfg.confirm_dangerous)
        self.input = inp or Input(cfg.realtime_click_hold_ms, on_inject=self.safety.note_inject)
        self._stream_fn = stream_fn
        self._capture_fn = capture_fn
        self.verbose = verbose

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _grab_frame(self, *, region: Rect | None, full: bool) -> tuple[Frame, dict]:
        if self._capture_fn is not None:
            return self._capture_fn()
        if region is not None:
            return capture(region), {"region": region}
        if full:
            return capture(), {"full": True}
        return capture_active_window()

    def _wait_brief_change(
        self,
        baseline: np.ndarray | None,
        region: Rect | None,
        max_wait_ms: float,
    ) -> bool:
        if baseline is None or max_wait_ms <= 0 or region is None or self._capture_fn is not None:
            return True
        deadline = time.monotonic() + max_wait_ms / 1000.0
        while time.monotonic() < deadline:
            try:
                cur_t, _, _ = capture_fast_thumb(region)
                if diff(baseline, cur_t) > self.cfg.diff_threshold:
                    return True
            except (ScreenLockedError, Aborted):
                raise
            except Exception:
                break
            time.sleep(0.008)
        return False

    def _stream_type_delta(self, text: str) -> None:
        """Type streamed text live, routing newlines/tabs to real Return/Tab key events for macOS app compatibility."""
        if not text:
            return
        buf: list[str] = []
        for ch in text:
            if ch == "\n":
                if buf:
                    self.input.type_unicode("".join(buf), chunk=4)
                    buf.clear()
                self.input.hotkey("return")
            elif ch == "\t":
                if buf:
                    self.input.type_unicode("".join(buf), chunk=4)
                    buf.clear()
                self.input.hotkey("tab")
            elif ch != "\r":
                buf.append(ch)
        if buf:
            self.input.type_unicode("".join(buf), chunk=4)

    def _dispatch_action(self, act: RILAction, frame: Frame) -> tuple[bool, str]:
        """Execute a parsed RILAction directly via CoreGraphics Input."""
        cm = self.cfg.realtime_coord_mode
        op = act.op
        if op in ("noop", "done", "fail"):
            return True, op

        self.safety.check()

        if op in ("click", "dclick", "tclick", "rclick", "move"):
            pt = to_screen_xy(act.coords[0], act.coords[1], frame, cm)
            if pt is None:
                return False, f"coords out of bounds: {act.coords}"
            sx, sy = pt
            if op == "move":
                self.input.move(sx, sy)
                return True, "move"
            count = {"dclick": 2, "tclick": 3}.get(op, 1)
            btn = "right" if op == "rclick" else "left"
            self.input.click(sx, sy, btn, count)
            return True, op

        if op == "drag":
            p1 = to_screen_xy(act.coords[0], act.coords[1], frame, cm)
            p2 = to_screen_xy(act.coords[2], act.coords[3], frame, cm)
            if p1 is None or p2 is None:
                return False, f"drag coords out of bounds: {act.coords}"
            self.input.drag(p1[0], p1[1], p2[0], p2[1], duration_ms=act.duration or 140.0)
            return True, "drag"

        if op == "type":
            if act.streamed:
                return True, "type-streamed"
            if act.text:
                self.input.type_text(act.text, self.cfg.paste_threshold_chars)
            return True, "type"

        if op == "key":
            if _is_dangerous_hotkey(act.keys):
                if not self.safety.approve(act.describe(), True):
                    return False, "rejected dangerous hotkey"
            self.input.hotkey(*act.keys)
            return True, "key"

        if op == "scroll":
            dy, dx = act.scroll
            if len(act.coords) >= 2:
                pt = to_screen_xy(act.coords[0], act.coords[1], frame, cm)
                sx, sy = pt if pt is not None else frame.screen_rect.center
            else:
                sx, sy = frame.screen_rect.center
            self.input.scroll(sx, sy, dy=dy, dx=dx)
            return True, "scroll"

        if op == "wait":
            if act.duration > 0:
                time.sleep(act.duration)
            return True, "wait"

        return False, f"unknown op {op}"

    def run(
        self,
        task: str,
        *,
        region: Rect | None = None,
        full: bool = False,
        max_turns: int | None = None,
        wait_change_ms: float | None = None,
    ) -> RealtimeResult:
        if self._stream_fn is None and not self.cfg.planner.enabled:
            raise RuntimeError("Planner model not configured: set FASTCUA_PLANNER_MODEL (+ BASE_URL / API_KEY)")

        if self._capture_fn is None and self.cfg.use_native and self.cfg.use_sck:
            try:
                start_sck(60)
            except Exception:
                pass

        log = RunLog(self.cfg.runs_dir, f"[realtime] {task}", self.cfg.save_screenshots)
        hk = self.safety.start_hotkey()
        self._say(
            f"⚡ realtime: {task}\n"
            f"  mode=pure-vision RIL ({self.cfg.realtime_coord_mode}, max_side={self.cfg.realtime_max_side}, q={self.cfg.realtime_jpeg_quality}) | "
            f"safety: failsafe=top-left, kill={'ctrl+alt+cmd+k' if hk else 'n/a'}, Ctrl-C"
        )

        turns_limit = max_turns if max_turns is not None else self.cfg.realtime_max_turns
        wait_ms = wait_change_ms if wait_change_ms is not None else self.cfg.realtime_wait_change_ms
        min_interval_s = self.cfg.realtime_min_interval_ms / 1000.0

        t_start = time.monotonic()
        last_action_ts: float | None = None
        last_actions_str = "none"
        prev_thumb: np.ndarray | None = None
        consecutive_empty = 0
        metrics_list: list[RealtimeTurnMetrics] = []
        ok = False
        summary = ""

        # Temporarily apply faster click_hold_ms if using an external Input
        orig_hold = self.input.hold
        self.input.hold = self.cfg.realtime_click_hold_ms / 1000.0

        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fc-rt")
        ctx = RealtimeContext(
            task,
            coord_mode=self.cfg.realtime_coord_mode,
            full_turns=self.cfg.realtime_vision_turns,
            history_turns=self.cfg.realtime_history_turns,
            history_side=self.cfg.realtime_history_side,
            pool=pool,
        )

        try:
            for turn_idx in range(1, turns_limit + 1):
                self.safety.check()
                t_turn = time.monotonic()

                # 1. Capture frame (zero AX / zero OCR)
                t_cap = time.monotonic()
                frame, info = self._grab_frame(region=region, full=full)
                capture_ms = (time.monotonic() - t_cap) * 1000.0

                cur_thumb = thumb(frame)
                changed = True if prev_thumb is None else (diff(prev_thumb, cur_thumb) > self.cfg.diff_threshold)
                prev_thumb = cur_thumb

                # 2. Fast resize & encode JPEG
                t_enc = time.monotonic()
                wire_frame = _fast_resize(frame, self.cfg.realtime_max_side)
                img_part = vlm.image_part(wire_frame, quality=self.cfg.realtime_jpeg_quality)
                encode_ms = (time.monotonic() - t_enc) * 1000.0

                dt_ms = 0 if last_action_ts is None else int(round((time.monotonic() - last_action_ts) * 1000.0))
                meta = f"turn={turn_idx} dt={dt_ms}ms changed={'yes' if changed else 'no'} last={last_actions_str}"
                ctx.add_user_frame(wire_frame, img_part, meta)
                wire_msgs = ctx.build_messages()

                # 3. Stream VLM deltas & execute RIL actions live
                parser = RILStreamParser()
                raw_chunks: list[str] = []
                turn_actions: list[str] = []
                ttft_ms = 0.0
                act_ms_total = 0.0
                saw_first_token = False
                done_flag = False
                fail_flag = False
                had_mutating_action = False
                t_req = time.monotonic()

                stream = (
                    self._stream_fn(wire_msgs)
                    if self._stream_fn is not None
                    else vlm.chat_stream(
                        self.cfg.planner,
                        wire_msgs,
                        max_tokens=self.cfg.realtime_max_tokens,
                        temperature=0.0,
                    )
                )

                for delta in stream:
                    if not saw_first_token:
                        ttft_ms = (time.monotonic() - t_req) * 1000.0
                        saw_first_token = True
                    raw_chunks.append(delta)
                    events = parser.feed(delta)
                    for ev in events:
                        if isinstance(ev, RILTypeDelta):
                            t_a = time.monotonic()
                            self.safety.check()
                            self._stream_type_delta(ev.text)
                            act_ms_total += (time.monotonic() - t_a) * 1000.0
                            had_mutating_action = True
                        elif isinstance(ev, RILAction):
                            t_a = time.monotonic()
                            ok_act, detail = self._dispatch_action(ev, wire_frame)
                            act_ms_total += (time.monotonic() - t_a) * 1000.0
                            turn_actions.append(ev.describe() if ok_act else f"{ev.describe()}!ERR({detail})")
                            if ev.op not in ("noop", "done", "fail", "wait"):
                                had_mutating_action = True
                            if ev.op == "done":
                                done_flag = True
                                summary = ev.text or "done"
                            elif ev.op == "fail":
                                fail_flag = True
                                summary = ev.text or "failed"

                # Flush any trailing unterminated command at end of stream
                for ev in parser.finish():
                    if isinstance(ev, RILAction):
                        t_a = time.monotonic()
                        ok_act, detail = self._dispatch_action(ev, wire_frame)
                        act_ms_total += (time.monotonic() - t_a) * 1000.0
                        turn_actions.append(ev.describe() if ok_act else f"{ev.describe()}!ERR({detail})")
                        if ev.op not in ("noop", "done", "fail", "wait"):
                            had_mutating_action = True
                        if ev.op == "done":
                            done_flag = True
                            summary = ev.text or "done"
                        elif ev.op == "fail":
                            fail_flag = True
                            summary = ev.text or "failed"

                decode_ms = max(0.0, (time.monotonic() - t_req) * 1000.0 - ttft_ms)
                raw_reply = "".join(raw_chunks).strip()
                ctx.set_assistant_reply(raw_reply or "«noop!»")
                if had_mutating_action:
                    last_action_ts = time.monotonic()
                last_actions_str = " ".join(turn_actions) if turn_actions else "noop"
                if not raw_reply and not turn_actions:
                    consecutive_empty += 1
                else:
                    consecutive_empty = 0

                total_ms = (time.monotonic() - t_turn) * 1000.0
                m = RealtimeTurnMetrics(
                    turn=turn_idx,
                    capture_ms=capture_ms,
                    encode_ms=encode_ms,
                    ttft_ms=ttft_ms,
                    decode_ms=decode_ms,
                    act_ms=act_ms_total,
                    total_ms=total_ms,
                    changed=changed,
                    actions=turn_actions,
                    raw=raw_reply,
                )
                metrics_list.append(m)
                self._say(
                    f"  ⚡ #{turn_idx:02d} {last_actions_str:<36} "
                    f"(cap {capture_ms:.0f}, enc {encode_ms:.0f}, ttft {ttft_ms:.0f}, dec {decode_ms:.0f}, act {act_ms_total:.0f}, tot {total_ms:.0f} ms)"
                )
                log.log({
                    "event": "realtime_turn",
                    "turn": turn_idx,
                    "changed": changed,
                    "actions": turn_actions,
                    "raw": raw_reply,
                    "timings": {
                        "capture_ms": capture_ms,
                        "encode_ms": encode_ms,
                        "ttft_ms": ttft_ms,
                        "decode_ms": decode_ms,
                        "act_ms": act_ms_total,
                        "total_ms": total_ms,
                    },
                    "shot": log.shot(wire_frame, f"rt_{turn_idx}"),
                })

                if done_flag:
                    ok = True
                    break
                if fail_flag:
                    ok = False
                    break
                if consecutive_empty >= 5:
                    summary = "stopped after 5 consecutive empty model replies"
                    ok = False
                    break

                # Optional brief change-wait (useful for slower apps; 0 ms for Aim Trainer / games)
                if had_mutating_action and wait_ms > 0:
                    target_rect = region or info.get("window_rect") or (virtual_screen() if full else frame.screen_rect)
                    self._wait_brief_change(prev_thumb, target_rect, wait_ms)

                if min_interval_s > 0:
                    rem = min_interval_s - (time.monotonic() - t_turn)
                    if rem > 0:
                        time.sleep(rem)
        except (Aborted, ScreenLockedError) as e:
            self._say(f"■ aborted: {e}")
            summary = str(e)
            ok = False
        except KeyboardInterrupt:
            self._say("■ interrupted")
            summary = "interrupted"
            ok = False
        finally:
            self.input.hold = orig_hold
            pool.shutdown(wait=False, cancel_futures=True)
            dt_all = time.monotonic() - t_start
            self._say(f"{'✔ done' if ok else '✘ stopped'} in {dt_all:.2f}s ({len(metrics_list)} turns) — log: {log.dir}")
            log.log({"event": "result", "success": ok, "seconds": dt_all, "turns": len(metrics_list), "summary": summary})
            log.close()
            self.safety.stop()

        return RealtimeResult(ok=ok, turns=len(metrics_list), elapsed_s=time.monotonic() - t_start, summary=summary, metrics=metrics_list)
