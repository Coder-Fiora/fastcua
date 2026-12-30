"""Compact Real-time Interaction Language (RIL) & token-by-token streaming parser.

Reduces per-action output from ~50-80 JSON/tool-call tokens down to ~6-9 tokens, and enables
live streaming execution (e.g. typing characters as tokens arrive before the command finishes).

Grammar (guillemets «...» or ASCII fallback <<...>>):
  «click!x,y»              left click at (x, y)
  «dclick!x,y»             double click
  «tclick!x,y»             triple click
  «rclick!x,y»             right click
  «move!x,y»               move pointer
  «drag!x1,y1,x2,y2»       smooth drag (optional 5th arg: duration_ms)
  «type!"hello world"»     stream text live as tokens arrive (supports \", \\, \n, \t)
  «key!cmd+l»              press key or hotkey combo (e.g. return, esc, cmd+shift+s)
  «scroll!x,y,dy»          scroll at (x, y) by dy lines (optional 4th arg: dx)
  «wait!0.15»              pause in seconds (clamped 0..5s)
  «noop!»                  wait one frame without acting (e.g. UI/game still rendering)
  «done!» / «done!"msg"»   task complete
  «fail!"reason"»          task impossible
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterator

from .geometry import Frame

_OP_ALIASES: dict[str, str] = {
    "c": "click",
    "click": "click",
    "dc": "dclick",
    "dclick": "dclick",
    "double_click": "dclick",
    "tc": "tclick",
    "tclick": "tclick",
    "triple_click": "tclick",
    "rc": "rclick",
    "rclick": "rclick",
    "right_click": "rclick",
    "m": "move",
    "move": "move",
    "drag": "drag",
    "t": "type",
    "type": "type",
    "k": "key",
    "key": "key",
    "hotkey": "key",
    "s": "scroll",
    "scroll": "scroll",
    "w": "wait",
    "wait": "wait",
    "noop": "noop",
    "pass": "noop",
    "goto": "goto",
    "nav": "goto",
    "navigate": "goto",
    "done": "done",
    "finish": "done",
    "fail": "fail",
}


@dataclass(frozen=True)
class RILTypeDelta:
    """Incremental text chunk emitted while a «type!"..."» command is still streaming."""
    text: str


@dataclass(frozen=True)
class RILAction:
    """A complete parsed RIL action."""
    op: str
    coords: tuple[float, ...] = ()
    text: str = ""
    keys: tuple[str, ...] = ()
    scroll: tuple[int, int] = (0, 0)  # (dy, dx)
    duration: float = 0.0             # seconds for wait, ms for drag
    streamed: bool = False            # True if text was already typed via RILTypeDelta
    raw: str = ""

    def describe(self) -> str:
        if self.op in ("click", "dclick", "tclick", "rclick", "move") and len(self.coords) >= 2:
            return f"«{self.op}!{self.coords[0]:.0f},{self.coords[1]:.0f}»"
        if self.op == "drag" and len(self.coords) >= 4:
            return (
                f"«drag!{self.coords[0]:.0f},{self.coords[1]:.0f},"
                f"{self.coords[2]:.0f},{self.coords[3]:.0f}»"
            )
        if self.op == "type":
            preview = self.text[:40] + ("..." if len(self.text) > 40 else "")
            return f'«type!"{preview}"»'
        if self.op == "key":
            return f"«key!{'+'.join(self.keys)}»"
        if self.op == "scroll":
            dy, dx = self.scroll
            if len(self.coords) >= 2:
                return f"«scroll!{self.coords[0]:.0f},{self.coords[1]:.0f},{dy},{dx}»"
            return f"«scroll!{dy},{dx}»"
        if self.op == "wait":
            return f"«wait!{self.duration:.2f}»"
        if self.op == "goto":
            return f'«goto!"{self.text[:80]}"»'
        if self.op == "invalid":
            return self.raw or f"«invalid!{self.text[:60]}»"
        if self.op in ("done", "fail") and self.text:
            return f'«{self.op}!"{self.text[:60]}"»'
        return f"«{self.op}!»"


RILEvent = RILAction | RILTypeDelta

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_STRICT_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _parse_strict_nums(arg: str, *, min_count: int, max_count: int) -> list[float] | None:
    s = arg.strip()
    if not s:
        return [] if min_count == 0 else None
    parts = [p.strip() for p in s.split(",")]
    if not (min_count <= len(parts) <= max_count):
        return None
    nums: list[float] = []
    for p in parts:
        if not _STRICT_NUM_RE.fullmatch(p):
            return None
        nums.append(float(p))
    return nums


def _unescape(s: str) -> str:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            nxt = s[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "t":
                out.append("\t")
            elif nxt == "r":
                out.append("\r")
            elif nxt in ('"', "'", "\\"):
                out.append(nxt)
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_quotes(arg: str) -> str:
    s = arg.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return _unescape(s[1:-1])
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return _unescape(s[1:-1])
    return _unescape(s)


def parse_command(op_raw: str, arg_raw: str, *, streamed: bool = False, raw: str = "") -> RILAction:
    """Parse a single RIL op + argument payload into a RILAction (returns op='invalid' on malformed input)."""
    op_clean = op_raw.strip()
    op = _OP_ALIASES.get(op_clean.lower())
    if op is None:
        return RILAction(op="invalid", text=f"unknown op {op_clean!r}", raw=raw)
    arg = arg_raw.strip()

    if op in ("click", "dclick", "tclick", "rclick", "move"):
        nums = _parse_strict_nums(arg, min_count=2, max_count=2)
        if nums is None:
            return RILAction(op="invalid", text=f"{op} requires exactly 2 numeric coordinates", raw=raw)
        return RILAction(op=op, coords=(nums[0], nums[1]), raw=raw)

    if op == "drag":
        nums = _parse_strict_nums(arg, min_count=4, max_count=5)
        if nums is None:
            return RILAction(op="invalid", text="drag requires 4 or 5 numeric arguments", raw=raw)
        dur = max(20.0, min(2000.0, nums[4])) if len(nums) >= 5 else 140.0
        return RILAction(op="drag", coords=(nums[0], nums[1], nums[2], nums[3]), duration=dur, raw=raw)

    if op == "type":
        txt = _strip_quotes(arg)
        return RILAction(op="type", text=txt, streamed=streamed, raw=raw)

    if op == "key":
        clean = _strip_quotes(arg)
        keys = tuple(k.strip().lower() for k in re.split(r"[+\s,]+", clean) if k.strip())
        if not keys:
            return RILAction(op="invalid", text="key requires at least one key", raw=raw)
        return RILAction(op="key", keys=keys, raw=raw)

    if op == "scroll":
        nums = _parse_strict_nums(arg, min_count=1, max_count=4)
        if nums is None:
            return RILAction(op="invalid", text="scroll requires 1 to 4 numeric arguments", raw=raw)
        if len(nums) >= 3:
            dy = int(round(nums[2]))
            dx = int(round(nums[3])) if len(nums) >= 4 else 0
            return RILAction(op="scroll", coords=(nums[0], nums[1]), scroll=(dy, dx), raw=raw)
        dy = int(round(nums[0]))
        dx = int(round(nums[1])) if len(nums) >= 2 else 0
        return RILAction(op="scroll", scroll=(dy, dx), raw=raw)

    if op == "wait":
        nums = _parse_strict_nums(arg, min_count=0, max_count=1)
        if nums is None:
            return RILAction(op="invalid", text="wait requires 0 or 1 numeric argument", raw=raw)
        dur = max(0.0, min(5.0, nums[0])) if nums else 0.1
        return RILAction(op="wait", duration=dur, raw=raw)

    if op == "noop":
        return RILAction(op="noop", raw=raw)

    if op == "goto":
        txt = _strip_quotes(arg).strip()
        if not txt:
            return RILAction(op="invalid", text="goto requires URL", raw=raw)
        return RILAction(op="goto", text=txt, raw=raw)

    if op in ("done", "fail"):
        txt = _strip_quotes(arg) if arg else ""
        return RILAction(op=op, text=txt, raw=raw)

    return RILAction(op="invalid", text=f"unsupported op {op_clean!r}", raw=raw)


class RILStreamParser:
    """Incremental character/token stream parser for RIL.

    Feeds arbitrary string chunks from SSE deltas and yields:
      - `RILTypeDelta(text)` immediately as characters arrive inside `«type!"..."»`
      - `RILAction(...)` immediately when each command closes with `»` (or `>>`)
    """

    def __init__(self) -> None:
        self._state: str = "IDLE"
        self._pending_open: bool = False   # saw single '<' in IDLE
        self._ascii_delim: bool = False    # opened with '<<' instead of '«'
        self._op_buf: list[str] = []
        self._arg_buf: list[str] = []
        self._type_quote: str = ""
        self._type_in_str: bool = False
        self._type_done_str: bool = False
        self._type_escape: bool = False
        self._type_streamed: list[str] = []
        self._pending_close: bool = False  # saw single '>' when ascii_delim=True

    def _reset_cmd(self) -> None:
        self._state = "IDLE"
        self._pending_open = False
        self._ascii_delim = False
        self._op_buf.clear()
        self._arg_buf.clear()
        self._type_quote = ""
        self._type_in_str = False
        self._type_done_str = False
        self._type_escape = False
        self._type_streamed.clear()
        self._pending_close = False

    def feed(self, chunk: str) -> list[RILEvent]:
        events: list[RILEvent] = []
        for ch in chunk:
            self._step_char(ch, events)
        return events

    def finish(self) -> list[RILEvent]:
        """Flush any unterminated command at end-of-stream; never execute truncated syntax as valid."""
        events: list[RILEvent] = []
        if self._state == "ARGS" and self._op_buf:
            op_raw = "".join(self._op_buf)
            arg_raw = "".join(self._arg_buf)
            events.append(
                RILAction(
                    op="invalid",
                    text=f"unterminated RIL command: {op_raw}",
                    raw=f"«{op_raw}!{arg_raw}",
                )
            )
        elif self._state == "OP" and self._op_buf:
            op_raw = "".join(self._op_buf)
            events.append(RILAction(op="invalid", text="unterminated RIL command", raw=f"«{op_raw}"))
        elif self._state == "TYPE_ARGS":
            txt = "".join(self._type_streamed)
            events.append(
                RILAction(
                    op="invalid",
                    text="unterminated type command",
                    streamed=bool(self._type_streamed),
                    raw=f'«type!"{txt}',
                )
            )
        self._reset_cmd()
        return events

    def _step_char(self, ch: str, events: list[RILEvent]) -> None:
        if self._state == "IDLE":
            if ch == "«":
                self._pending_open = False
                self._ascii_delim = False
                self._state = "OP"
                return
            if self._pending_open:
                self._pending_open = False
                if ch == "<":
                    self._ascii_delim = True
                    self._state = "OP"
                    return
            if ch == "<":
                self._pending_open = True
            return

        if self._state != "IDLE" and not self._type_in_str and self._ascii_delim and ch == "»":
            events.append(RILAction(op="invalid", streamed=bool(self._type_streamed),
                                    text="mismatched RIL closing delimiter"))
            self._reset_cmd()
            return
        if self._state == "OP":
            if self._pending_close and ch != ">":
                events.append(RILAction(op="invalid", text="invalid command name"))
                self._reset_cmd()
                return
            if ch == "«":
                events.append(RILAction(op="invalid", text="nested RIL command"))
                self._op_buf.clear()
                self._ascii_delim = False
                self._pending_close = False
                return
            if self._ascii_delim and ch == "<" and not self._op_buf:
                return  # tolerate extra leading '<' (e.g. '<<<click!1,2>>')
            if ch == "!":
                op_canon = _OP_ALIASES.get("".join(self._op_buf).strip().lower())
                if op_canon == "type":
                    self._state = "TYPE_ARGS"
                else:
                    self._state = "ARGS"
                return
            if ch == "»":
                # Tolerate «done» / «noop» without '!'
                op_raw = "".join(self._op_buf)
                act = parse_command(op_raw, "", raw=f"«{op_raw}»")
                if act is not None:
                    events.append(act)
                self._reset_cmd()
                return
            if self._ascii_delim and ch == ">":
                if self._pending_close:
                    op_raw = "".join(self._op_buf)
                    act = parse_command(op_raw, "", raw=f"<<{op_raw}>>")
                    if act is not None:
                        events.append(act)
                    self._reset_cmd()
                    return
                self._pending_close = True
                return
            if len(self._op_buf) > 24 or ch in ("\n", "\r"):
                events.append(RILAction(op="invalid", text="invalid command name"))
                self._reset_cmd()
                return
            self._op_buf.append(ch)
            return

        if self._state == "TYPE_ARGS":
            if not self._type_in_str and not self._type_done_str:
                if ch in ('"', "'"):
                    self._type_quote = ch
                    self._type_in_str = True
                    return
                if ch == "»":
                    events.append(RILAction(op="invalid", text="type requires text", raw="«type!»"))
                    self._reset_cmd()
                    return
                if self._ascii_delim and ch == ">":
                    if self._pending_close:
                        events.append(RILAction(op="invalid", text="type requires text", raw="<<type!>>"))
                        self._reset_cmd()
                        return
                    self._pending_close = True
                    return
                self._pending_close = False
                if ch.isspace():
                    return
                # Unquoted type payload: fall back to ARGS mode
                self._arg_buf.append(ch)
                self._state = "ARGS"
                return

            if self._type_in_str:
                if self._type_escape:
                    self._type_escape = False
                    decoded = {"n": "\n", "t": "\t", "r": "\r"}.get(ch, ch)
                    self._type_streamed.append(decoded)
                    events.append(RILTypeDelta(decoded))
                    return
                if ch == "\\":
                    self._type_escape = True
                    return
                if ch == self._type_quote:
                    self._type_in_str = False
                    self._type_done_str = True
                    return
                self._type_streamed.append(ch)
                events.append(RILTypeDelta(ch))
                return

            # After closing quote, wait for '»' or '>>'
            if ch == "»":
                txt = "".join(self._type_streamed)
                events.append(RILAction(op="type", text=txt, streamed=True, raw=f'«type!"{txt}"»'))
                self._reset_cmd()
                return
            if self._ascii_delim and ch == ">":
                if self._pending_close:
                    txt = "".join(self._type_streamed)
                    events.append(RILAction(op="type", text=txt, streamed=True, raw=f'<<type!"{txt}">>'))
                    self._reset_cmd()
                    return
                self._pending_close = True
                return
            if not ch.isspace() or self._pending_close:
                events.append(RILAction(op="invalid", streamed=bool(self._type_streamed),
                                        text="unexpected data after quoted text"))
                self._reset_cmd()
            return

        if self._state == "ARGS":
            if ch == "»":
                op_raw = "".join(self._op_buf)
                arg_raw = "".join(self._arg_buf)
                act = parse_command(op_raw, arg_raw, raw=f"«{op_raw}!{arg_raw}»")
                if act is not None:
                    events.append(act)
                self._reset_cmd()
                return
            if self._ascii_delim and ch == ">":
                if self._pending_close:
                    op_raw = "".join(self._op_buf)
                    arg_raw = "".join(self._arg_buf)
                    act = parse_command(op_raw, arg_raw, raw=f"<<{op_raw}!{arg_raw}>>")
                    if act is not None:
                        events.append(act)
                    self._reset_cmd()
                    return
                self._pending_close = True
                return
            if self._pending_close:
                self._arg_buf.append(">")
                self._pending_close = False
            self._arg_buf.append(ch)


def parse_ril(text: str) -> list[RILAction]:
    """Parse all RIL actions from a complete response string."""
    p = RILStreamParser()
    evts = p.feed(text) + p.finish()
    return [e for e in evts if isinstance(e, RILAction)]


def to_screen_xy(x: float, y: float, frame: Frame, coord_mode: str = "rel1000") -> tuple[float, float] | None:
    """Convert RIL coordinates to global macOS screen points using `frame`'s affine mapping."""
    cm = (coord_mode or "rel1000").strip().lower()
    if cm == "abs":
        if not (0 <= x <= frame.width and 0 <= y <= frame.height):
            return None
        return frame.to_screen(x, y)
    if cm == "rel1":
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        return frame.to_screen(x * frame.width, y * frame.height)
    # Default: rel1000 (0..1000 normalized)
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return frame.rel1000_to_screen(x, y)


def build_ril_system_prompt(coord_mode: str = "rel1000", *, allow_goto: bool = False) -> str:
    """Ultra-terse system prompt for zero-thought, low-latency pure-vision RIL control."""
    if coord_mode == "abs":
        coord_spec = "Coordinates (x,y) are exact image pixels (0,0 = top-left)."
    elif coord_mode == "rel1":
        coord_spec = "Coordinates (x,y) are normalized floats 0.0-1.0 (0,0 = top-left)."
    else:
        coord_spec = "Coordinates (x,y) are integers normalized to 0-1000 (0,0 = top-left, 1000,1000 = bottom-right)."
    goto_cmd = ' «goto!"url"»' if allow_goto else ""
    goto_rule = (
        "\n- To open or change URLs in this isolated browser, ALWAYS use «goto!\"https://...\"» (do NOT press Cmd+L)."
        if allow_goto
        else ""
    )
    return (
        "You are a real-time macOS computer-use agent. Act IMMEDIATELY with ZERO prose or explanation.\n"
        "Output ONLY one or more compact RIL commands:\n"
        "  «click!x,y» «dclick!x,y» «rclick!x,y» «move!x,y» «drag!x1,y1,x2,y2»\n"
        f'  «type!"text"» «key!cmd+l» «scroll!x,y,-5» «wait!0.1»{goto_cmd} «noop!» «done!» «fail!"reason"»\n'
        f"{coord_spec}\n"
        "Rules:\n"
        "- No thoughts, no markdown, no JSON — output ONLY «...» commands.\n"
        "- Each turn includes dt=<ms>ms since your last action. If dt is small and the app/game is still updating, output «noop!» instead of blindly repeating clicks.\n"
        "- Emit multiple commands back-to-back only when certain (e.g. «click!500,300»«type!\"hello\"»«key!return»)."
        f"{goto_rule}\n"
        "- Output «done!» as soon as the goal is achieved."
    )
