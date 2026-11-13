"""Step protocol between L2 planner and L1/L0 executors + the L2 planner itself.

The planner outputs *semantic* steps (never coordinates). Grounding is L1's job.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import vlm
from .config import ModelEndpoint
from .geometry import Frame

ACTIONS = {"click", "double_click", "right_click", "type", "hotkey", "scroll", "open_app", "wait", "wait_for"}


@dataclass
class Step:
    action: str
    label: str | None = None     # exact visible text / accessible name of the target (for AX + OCR)
    target: str | None = None    # visual description of the target (for VLM grounding)
    role: str | None = None      # optional AX role hint: button, textfield, menuitem...
    rel: list[float] | None = None   # optional [rx, ry] (0..1) relative to active window for icon-only targets
    xy: list[float] | None = None    # optional [x, y] screen points
    text: str | None = None      # for type; app name for open_app
    url: str | None = None       # optional URL for open_app
    app: str | None = None       # optional expected frontmost app/bundle guard
    keys: list[str] = field(default_factory=list)  # for hotkey
    replace: bool = False        # type: replace existing field content
    scroll: int = -5             # scroll amount (lines); <0 = down
    expect: dict = field(default_factory=lambda: {"type": "changes"})  # postcondition
    dangerous: bool = False
    reason: str = ""

    @property
    def needs_target(self) -> bool:
        return self.action in ("click", "double_click", "right_click") or (
            self.action in ("type", "scroll") and bool(self.label or self.target or self.rel or self.xy))

    def describe(self) -> str:
        parts = [self.action]
        if self.label:
            parts.append(f"[{self.label}]")
        elif self.target:
            parts.append(f"<{self.target}>")
        if self.text:
            parts.append(repr(self.text[:60]))
        if self.keys:
            parts.append("+".join(self.keys))
        return " ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d and d[k] is not None}
        st = cls(**known)
        st.action = st.action.lower().strip()
        if isinstance(st.keys, str):
            st.keys = [k for k in re.split(r"[+\s]+", st.keys) if k]
        if not isinstance(st.expect, dict):
            st.expect = {"type": "changes"}
        return st


@dataclass
class Plan:
    status: str             # continue | done | fail
    steps: list[Step]
    thought: str = ""
    raw: str = ""


PLANNER_SYSTEM = """You control a macOS computer to complete the user's task as FAST as possible.
You see a screenshot of the active window plus a list of accessible UI elements.

Reply with ONE JSON object:
{"thought": "<=2 short sentences",
 "status": "continue" | "done" | "fail",
 "steps": [ <step>, ... ]}

status: "continue" = run steps then show me the new screen; "done" = task will be complete after these steps
(or already complete with steps=[]); "fail" = impossible.

step fields:
  action: click | double_click | right_click | type | hotkey | scroll | open_app | wait | wait_for
  label:  EXACT visible text or accessible name of the target element (copy it verbatim). Omit for icon-only.
  target: short visual description of the target (always give it for click/type-into actions), e.g. "blue Save button bottom right"
  role:   optional: button | textfield | menuitem | checkbox | link | tab | cell
  text:   text to type (type), app name (open_app), or timeout seconds (wait / wait_for)
  keys:   for hotkey, e.g. ["cmd","shift","n"] or ["return"]
  replace: true to replace existing content of a text field
  expect: postcondition checked after the step:
          {"type":"text_appears","value":"...","timeout_s":5} | {"type":"text_disappears","value":"..."} |
          {"type":"changes"} | {"type":"none"}
  dangerous: true if irreversible (delete, send, pay, submit, purchase...)

SPEED RULES (very important):
- Batch: emit ALL steps you can confidently perform on the current screen (up to 6). Only stop the batch
  where you must see a new screen to decide.
- Prefer keyboard: hotkeys (cmd+f, cmd+l, cmd+n, cmd+s, tab, return, esc) beat hunting for buttons.
- Use open_app instead of clicking the Dock/Launchpad/Spotlight.
- For typing into a field: one "type" step with label/target of the field (it will be focused), not a separate click.
- Never invent labels; if unsure of exact text, omit label and give a good target description.
"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            text = text[a:b + 1]
    return json.loads(text)


def parse_plan(raw: str) -> Plan:
    d = _extract_json(raw)
    steps = []
    for s in d.get("steps") or []:
        try:
            st = Step.from_dict(s)
        except TypeError:
            continue
        if st.action in ACTIONS:
            steps.append(st)
    status = str(d.get("status", "continue")).lower()
    if status not in ("continue", "done", "fail"):
        status = "continue"
    return Plan(status, steps, str(d.get("thought", "")), raw)


class Planner:
    def __init__(self, ep: ModelEndpoint, max_side: int = 1280):
        self.ep = ep
        self.max_side = max_side

    def plan(self, task: str, frame: Frame, app_info: dict, ax_summary: str, history: list[str]) -> Plan:
        if not self.ep.enabled:
            raise RuntimeError("Planner model not configured: set FASTCUA_PLANNER_MODEL (+ BASE_URL / API_KEY)")
        img = frame.resized(self.max_side)
        hist = "\n".join(history[-25:]) or "(none)"
        ctx = (
            f"TASK: {task}\n\nFrontmost app: {app_info.get('app', '?')} ({app_info.get('bundle', '')})"
            f" — window: {app_info.get('window_title', '')!r}\n\n"
            f"Accessible elements (role:label):\n{ax_summary or '(unavailable)'}\n\n"
            f"Executed so far (with results):\n{hist}\n\nReturn the JSON now."
        )
        msgs = [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": [vlm.image_part(img), {"type": "text", "text": ctx}]},
        ]
        raw = vlm.chat(self.ep, msgs, max_tokens=1200, json_mode=True)
        try:
            return parse_plan(raw)
        except Exception as e:  # one repair attempt
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Invalid JSON ({e}). Reply with the JSON object only."}]
            raw = vlm.chat(self.ep, msgs, max_tokens=1200, json_mode=True)
            return parse_plan(raw)
