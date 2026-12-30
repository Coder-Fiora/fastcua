"""Step protocol between L2 planner and L1/L0 executors + model-agnostic L2 planner.

Works with ANY OpenAI-compatible model (cloud or local: Ollama, vLLM, LM Studio, Qwen,
DeepSeek, Claude, GPT, Gemini...):
- Uses standard Function Calling (`tools`) by default, with automatic JSON fallback for
  models/servers that don't support tool calling.
- Maintains a real multi-turn conversation (`PlannerSession`) with a sliding vision window
  so older screenshots are compacted to save tokens while preserving full action history.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import vlm
from .config import ModelEndpoint
from .geometry import Frame

ACTIONS = {
    "click", "double_click", "triple_click", "right_click",
    "move", "drag", "type", "hotkey", "scroll", "open_app", "goto", "wait", "wait_for", "shell", "applescript", "cdp",
}


@dataclass
class Step:
    action: str
    label: str | None = None     # exact visible text / accessible name of the target (for AX + OCR)
    target: str | None = None    # visual description of the target (for VLM grounding)
    role: str | None = None      # optional AX role hint: button, textfield, menuitem...
    near: str | None = None      # optional nearby text anchor to disambiguate duplicate labels
    index: int | None = None     # optional 1-based match index when multiple identical elements exist
    som: int | None = None       # optional 1-based Set-of-Mark index for unlabeled AX controls
    roi: list[float] | str | None = None  # optional crop region: preset ("top-right",...) or [x1,y1,x2,y2] (0..1)
    rel: list[float] | None = None   # optional [rx, ry] (0..1) relative to active window for icon-only targets
    xy: list[float] | None = None    # optional [x, y] screen points
    text: str | None = None      # for type; app name for open_app; shell command for shell
    url: str | None = None       # optional URL for open_app
    app: str | None = None       # optional expected frontmost app/bundle guard
    keys: list[str] = field(default_factory=list)  # for hotkey
    replace: bool = False        # type: replace existing field content
    scroll: int = -5             # vertical scroll amount (lines); <0 = down
    scroll_x: int = 0            # horizontal scroll amount (lines); <0 = right
    to_label: str | None = None  # drag destination target fields
    to_target: str | None = None
    to_som: int | None = None
    to_rel: list[float] | None = None
    to_xy: list[float] | None = None
    dx: float | None = None      # relative pixel/point delta for drag (or alias for scroll_x)
    dy: float | None = None
    duration_ms: float = 180.0   # drag duration
    expect: dict = field(default_factory=lambda: {"type": "changes"})  # postcondition
    dangerous: bool = False
    reason: str = ""

    def __post_init__(self):
        if not isinstance(self.expect, dict):
            self.expect = {"type": "changes"}

    @property
    def needs_target(self) -> bool:
        return self.action in ("click", "double_click", "triple_click", "right_click", "move", "drag") or (
            self.action in ("type", "scroll") and bool(self.som or self.label or self.target or self.rel or self.xy))

    def signature(self) -> tuple:
        """Compact hashable signature used by loop detection."""
        return (
            self.action,
            self.label or "",
            self.target or "",
            self.som,
            tuple(self.xy) if self.xy else None,
            tuple(self.rel) if self.rel else None,
            tuple(self.keys) if self.keys else (),
            (self.text or "")[:60],
        )

    def describe(self) -> str:
        parts = [self.action]
        if self.som is not None:
            parts.append(f"[#{self.som}]")
        elif self.label:
            parts.append(f"[{self.label}]")
        elif self.target:
            parts.append(f"<{self.target}>")
        if self.action == "drag":
            if self.to_som is not None:
                parts.append(f"->[#{self.to_som}]")
            elif self.to_label:
                parts.append(f"->[{self.to_label}]")
            elif self.to_target:
                parts.append(f"-><{self.to_target}>")
            elif self.to_xy:
                parts.append(f"->xy{self.to_xy}")
            elif self.to_rel:
                parts.append(f"->rel{self.to_rel}")
            elif self.dx is not None or self.dy is not None:
                parts.append(f"->({self.dx or 0:+.0f},{self.dy or 0:+.0f})")
        elif self.action == "scroll" and (self.scroll_x or self.dx):
            parts.append(f"x={self.scroll_x or self.dx}")
        if self.roi:
            parts.append(f"@{self.roi}")
        if self.near:
            parts.append(f"near={self.near!r}")
        if self.index is not None:
            parts.append(f"#{self.index}")
        if self.url:
            parts.append(self.url[:80])
        if self.text:
            parts.append(repr(self.text[:60]))
        if self.keys:
            parts.append("+".join(self.keys))
        return " ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        if not isinstance(d, dict) or not isinstance(d.get("action"), str):
            raise TypeError("step must be a dict with string 'action'")
        d2 = dict(d)
        act_low = d2.get("action", "").lower().strip()
        if act_low == "shell" and not d2.get("text") and d2.get("cmd"):
            d2["text"] = str(d2["cmd"])
        elif act_low == "applescript" and not d2.get("text") and d2.get("script"):
            d2["text"] = str(d2["script"])
        known = {k: d2[k] for k in cls.__dataclass_fields__ if k in d2 and d2[k] is not None}
        st = cls(**known)
        st.action = st.action.lower().strip()
        if st.action == "navigate":
            st.action = "goto"
        if st.action == "goto" and not st.url and st.text:
            st.url = st.text
        if isinstance(st.keys, str):
            st.keys = [k for k in re.split(r"[+\s]+", st.keys) if k]
        if st.action == "scroll" and (d.get("scroll_x") is not None or d.get("dx") is not None):
            if d.get("scroll_x") is None and st.dx is not None:
                st.scroll_x = int(st.dx)
            if d.get("scroll") is None:
                st.scroll = 0
        if not isinstance(st.expect, dict):
            st.expect = {"type": "changes"}
        return st


@dataclass
class Plan:
    status: str             # continue | done | fail | need_vision
    steps: list[Step]
    thought: str = ""
    raw: str = ""
    summary: str = ""
    want_som: bool = False
    want_roi: str | None = None


PLANNER_SYSTEM = """You control a macOS computer to complete the user's task as FAST and RELIABLY as possible.
You receive the active window's accessible UI elements, optional numbered Set-of-Mark controls ([#N]),
optional OCR text, and screenshots when visual context is needed.

You do NOT need to guess pixel coordinates: prefer `label` (exact visible text), `som` (#N index),
or `target` (short visual description for the local grounder).

Reply with ONE JSON object (or call one of the provided tools when available):
{"thought": "<=2 short sentences",
 "status": "continue" | "done" | "fail",
 "summary": "concise result when done/fail",
 "steps": [ <step>, ... ]}

status: "continue" = run steps then show me the new screen; "done" = task will be complete after these steps
(or already complete with steps=[]); "fail" = impossible.

step fields:
  action: click | double_click | triple_click | right_click | move | drag | type | hotkey | scroll | open_app | wait | wait_for
  label:  EXACT visible text or accessible name of the target element (copy it verbatim). Omit for icon-only.
  target: short visual description of the target (always give it for click/type-into actions), e.g. "blue Save button bottom right"
  role:   optional: button | textfield | menuitem | checkbox | link | tab | cell | slider
  near:   optional nearby text anchor to disambiguate duplicate labels
  index:  optional 1-based match index when multiple identical elements exist
  som:    optional 1-based mark index (e.g. 3 for [#3]) when clicking a numbered box on the screenshot
  roi:    optional window crop hint ("top-right" | "toolbar" | "bottom" | [x1,y1,x2,y2] 0..1) for small/dense icon targets
  rel:    optional [rx, ry] (0..1 relative to window) ONLY for pure icon/canvas targets with neither label nor som
  scroll / scroll_x: for scroll (lines; <0 down / right)
  to_label / to_target / to_som / to_rel / to_xy / dx / dy: destination for drag
  text:   text to type (type), app name (open_app), or timeout seconds (wait / wait_for)
  keys:   for hotkey, e.g. ["cmd","shift","n"] or ["return"]
  replace: true to replace existing content of a text field
  expect: postcondition checked after the step:
          {"type":"text_appears","value":"...","timeout_s":5} | {"type":"text_disappears","value":"..."} |
          {"type":"changes"} | {"type":"none"}
  dangerous: true if irreversible (delete, send, pay, submit, purchase...)

SPEED & RELIABILITY RULES:
- Batch: emit ALL steps you can confidently perform on the current screen (up to 6). Only stop the batch
  where you must see a new screen to decide.
- Prefer keyboard: hotkeys (cmd+f, cmd+l, cmd+n, cmd+s, tab, return, esc) beat hunting for buttons.
- Use open_app instead of clicking the Dock/Launchpad/Spotlight.
- For typing into a field: one "type" step with label/target of the field (it will be focused), not a separate click.
- Never invent labels; if unsure of exact text, omit label and give a good target description or use som.
- If a previous step failed or had no effect, do NOT blindly repeat it — switch strategy (hotkey, scroll, SoM, or request_vision).
"""

_SHELL_ADDON = (
    "\nHYBRID SHELL RULE: `shell` action (text: command) is enabled. "
    "Prefer `shell` for file operations, clipboard/text processing, or opening URLs when faster and safer than clicking UI.\n"
)
_APPLESCRIPT_ADDON = (
    "\nMACOS SCRIPTING RULE: `applescript` action (text: AppleScript source, or prefix `jxa:` for JavaScript for Automation) is enabled. "
    "When the observation indicates the active app is scriptable (e.g. Finder, Safari, Chrome, Notes, Mail, Calendar, Music), "
    "prefer a single `applescript` step over multi-click UI sequences; if it fails, fall back to GUI actions.\n"
    "BROWSER CDP RULE: When the observation shows `CDP listening on 127.0.0.1:...`, you can use `cdp` action "
    "with JSON in `text`, e.g. `{\"op\":\"dom\"}`, `{\"op\":\"click\",\"text\":\"Sign in\"}`, `{\"op\":\"type\",\"selector\":\"#q\",\"value\":\"hello\"}`, or `{\"op\":\"navigate\",\"url\":\"https://...\"}`.\n"
)


def planner_tools(allow_shell: bool = False, allow_applescript: bool = True) -> list[dict]:
    """Standard OpenAI-format Function Calling tool definitions for any compatible model."""
    action_enum = [
        "click", "double_click", "triple_click", "right_click",
        "move", "drag", "type", "hotkey", "scroll", "open_app", "wait", "wait_for",
    ]
    if allow_applescript:
        action_enum.extend(["applescript", "cdp"])
    if allow_shell:
        action_enum.append("shell")

    step_schema = {
        "type": "object",
        "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": action_enum},
            "label": {"type": "string", "description": "Exact visible text or accessible name"},
            "target": {"type": "string", "description": "Short visual description for local grounder"},
            "role": {"type": "string", "description": "AX role hint: button, textfield, menuitem, link, tab..."},
            "near": {"type": "string", "description": "Nearby text anchor to disambiguate duplicates"},
            "index": {"type": "integer", "description": "1-based index when multiple identical labels exist"},
            "som": {"type": "integer", "description": "1-based Set-of-Mark box index (#N)"},
            "roi": {"description": "Crop hint ('top-right','toolbar','bottom' or [x1,y1,x2,y2] 0..1)"},
            "rel": {"type": "array", "items": {"type": "number"}, "description": "[rx, ry] 0..1 relative to window"},
            "xy": {"type": "array", "items": {"type": "number"}, "description": "[x, y] screen points"},
            "text": {"type": "string", "description": "Text to type, app name for open_app, seconds for wait, or command for shell"},
            "url": {"type": "string", "description": "Optional URL for open_app"},
            "keys": {"type": "array", "items": {"type": "string"}, "description": "Hotkey sequence, e.g. ['cmd','l']"},
            "replace": {"type": "boolean", "description": "Replace existing text field content"},
            "scroll": {"type": "integer", "description": "Vertical scroll lines (<0 down)"},
            "scroll_x": {"type": "integer", "description": "Horizontal scroll lines (<0 right)"},
            "to_label": {"type": "string"},
            "to_target": {"type": "string"},
            "to_som": {"type": "integer"},
            "dx": {"type": "number"},
            "dy": {"type": "number"},
            "expect": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["changes", "none", "text_appears", "text_disappears"]},
                    "value": {"type": "string"},
                    "timeout_s": {"type": "number"},
                },
            },
            "dangerous": {"type": "boolean"},
        },
    }

    return [
        {
            "type": "function",
            "function": {
                "name": "act",
                "description": "Execute 1 to 6 semantic macOS GUI (or shell) steps on the current screen.",
                "parameters": {
                    "type": "object",
                    "required": ["thought", "steps"],
                    "properties": {
                        "thought": {"type": "string", "description": "Brief 1-2 sentence reasoning"},
                        "status": {
                            "type": "string",
                            "enum": ["continue", "done"],
                            "default": "continue",
                            "description": "Set 'done' if the task will be complete right after these steps.",
                        },
                        "summary": {"type": "string", "description": "Optional final result when status='done'"},
                        "steps": {"type": "array", "items": step_schema, "minItems": 1, "maxItems": 6},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "request_vision",
                "description": "Request a fresh screenshot (optionally zoomed to an ROI or overlaid with numbered SoM boxes).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string"},
                        "som": {"type": "boolean", "description": "Overlay numbered SoM boxes on all interactive controls"},
                        "roi": {"type": "string", "description": "Optional crop preset ('top-right','toolbar','bottom',...)"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "End the task once the goal is completed or confirmed impossible.",
                "parameters": {
                    "type": "object",
                    "required": ["status", "summary"],
                    "properties": {
                        "status": {"type": "string", "enum": ["done", "fail"]},
                        "summary": {"type": "string", "description": "Concise outcome or reason for failure"},
                    },
                },
            },
        },
    ]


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


def _steps_from_raw_list(raw_steps: list) -> list[Step]:
    steps: list[Step] = []
    for s in raw_steps or []:
        try:
            st = Step.from_dict(s)
        except (TypeError, AttributeError, ValueError):
            continue
        if st.action in ACTIONS:
            steps.append(st)
    return steps


def parse_plan(raw: str) -> Plan:
    d = _extract_json(raw)
    steps = _steps_from_raw_list(d.get("steps") or [])
    status = str(d.get("status", "continue")).lower()
    if status not in ("continue", "done", "fail", "need_vision"):
        status = "continue"
    return Plan(
        status,
        steps,
        str(d.get("thought", "")),
        raw,
        summary=str(d.get("summary", "")),
        want_som=bool(d.get("som", False)),
        want_roi=str(d["roi"]) if d.get("roi") else None,
    )


def parse_tool_plan(res: vlm.ChatResult) -> Plan | None:
    """Convert a ChatResult (standard tool_calls or plain JSON text) into a Plan."""
    if res.tool_calls:
        tc = res.tool_calls[0]
        args = tc.arguments or {}
        if tc.name == "act":
            steps = _steps_from_raw_list(args.get("steps") or [])
            status = str(args.get("status", "continue")).lower()
            if status not in ("continue", "done"):
                status = "continue"
            return Plan(
                status=status,
                steps=steps,
                thought=str(args.get("thought") or res.content or ""),
                raw=tc.raw_arguments,
                summary=str(args.get("summary", "")),
            )
        if tc.name == "request_vision":
            return Plan(
                status="need_vision",
                steps=[],
                thought=str(args.get("reason") or "requesting visual observation"),
                raw=tc.raw_arguments,
                want_som=bool(args.get("som", False)),
                want_roi=str(args["roi"]) if args.get("roi") else None,
            )
        if tc.name == "finish":
            st = str(args.get("status", "done")).lower()
            if st not in ("done", "fail"):
                st = "done"
            summary = str(args.get("summary") or res.content or "")
            return Plan(status=st, steps=[], thought=summary, raw=tc.raw_arguments, summary=summary)
    if res.content and "{" in res.content:
        try:
            return parse_plan(res.content)
        except Exception:
            pass
    return None


def compact_vision_messages(messages: list[dict], max_vision_turns: int = 2) -> list[dict]:
    """Return a shallow-copied message list keeping images only in the latest `max_vision_turns` user turns."""
    keep = max(1, int(max_vision_turns))
    img_turn_indices: list[int] = []
    for idx, m in enumerate(messages):
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
            img_turn_indices.append(idx)
    if len(img_turn_indices) <= keep:
        return list(messages)
    drop_set = set(img_turn_indices[:-keep])
    out: list[dict] = []
    for idx, m in enumerate(messages):
        if idx not in drop_set:
            out.append(m)
            continue
        new_parts = []
        for p in m["content"]:
            if isinstance(p, dict) and p.get("type") == "image_url":
                new_parts.append({"type": "text", "text": "[previous screenshot omitted to save tokens]"})
            else:
                new_parts.append(p)
        out.append({**m, "content": new_parts})
    return out


def _build_obs_text(
    task: str,
    app_info: dict,
    ax_summary: str,
    history: list[str],
    *,
    ocr_summary: str = "",
    som_summary: str = "",
    ax_diff: str = "",
    script_hint: str = "",
    recovery_hint: str = "",
    include_image: bool = True,
    multi_turn: bool = False,
) -> str:
    sections: list[str] = []
    if not multi_turn:
        sections.append(f"TASK: {task}")
    sections.append(
        f"Frontmost app: {app_info.get('app', '?')} ({app_info.get('bundle', '')}) — window: {app_info.get('window_title', '')!r}"
    )
    if script_hint:
        sections.append(f"macOS Scripting Capability:\n{script_hint}")
    if ax_diff:
        sections.append(f"UI changes since last turn:\n{ax_diff}")
    sections.append(f"Accessible elements (role:label):\n{ax_summary or '(unavailable)'}")
    if som_summary:
        sections.append(f"Numbered controls (use som: N):\n{som_summary}")
    if ocr_summary:
        sections.append(f"OCR text lines (screen_x,screen_y text):\n{ocr_summary}")
    if not include_image:
        sections.append(
            'Note: Screenshot omitted for speed (text-first mode). If you need to see the visual layout, '
            'call request_vision or reply {"thought":"need screenshot","status":"need_vision","steps":[]}.'
        )
    if recovery_hint:
        sections.append(recovery_hint)
    if history:
        label = "Last turn results:" if multi_turn else "Executed so far (with results):"
        sections.append(f"{label}\n" + "\n".join(history[-25:]))
    elif not multi_turn:
        sections.append("Executed so far (with results):\n(none)")
    return "\n\n".join(sections)


class PlannerSession:
    """Stateful multi-turn planner session with sliding vision window + auto tool/JSON fallback."""

    def __init__(self, planner: "Planner", task: str):
        self.planner = planner
        self.task = task
        sys_prompt = (
            PLANNER_SYSTEM
            + (_APPLESCRIPT_ADDON if planner.allow_applescript else "")
            + (_SHELL_ADDON if planner.allow_shell else "")
        )
        self.messages: list[dict] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"TASK: {task}\nI will send you each screen observation; decide the next actions."},
            {"role": "assistant", "content": "Ready. Send the current screen observation."},
        ]
        self._pending_tool_call_id: str | None = None
        self._pending_tool_name: str | None = None
        self._tools_supported: bool = planner.mode in ("auto", "tools")

    def step(
        self,
        frame: Frame | None,
        app_info: dict,
        ax_summary: str,
        recent_results: list[str],
        *,
        ocr_summary: str = "",
        som_summary: str = "",
        som_nodes: list | None = None,
        ax_diff: str = "",
        script_hint: str = "",
        recovery_hint: str = "",
        include_image: bool = True,
    ) -> Plan:
        if not self.planner.ep.enabled:
            raise RuntimeError("Planner model not configured: set FASTCUA_PLANNER_MODEL (+ BASE_URL / API_KEY)")

        # Close any previous assistant tool_call with a proper role="tool" result message
        if self._pending_tool_call_id is not None:
            tool_out = "\n".join(recent_results) if recent_results else "Observation refreshed."
            self.messages.append({
                "role": "tool",
                "tool_call_id": self._pending_tool_call_id,
                "name": self._pending_tool_name or "act",
                "content": tool_out,
            })
            self._pending_tool_call_id = None
            self._pending_tool_name = None

        ctx = _build_obs_text(
            self.task, app_info, ax_summary, recent_results,
            ocr_summary=ocr_summary, som_summary=som_summary, ax_diff=ax_diff,
            script_hint=script_hint, recovery_hint=recovery_hint, include_image=include_image, multi_turn=True,
        )
        if include_image and frame is not None:
            img = frame.resized(self.planner.max_side)
            if som_nodes:
                img = vlm.annotate_som(img, som_nodes)
            user_content: list[dict] | str = [vlm.image_part(img), {"type": "text", "text": ctx}]
        else:
            user_content = ctx
        self.messages.append({"role": "user", "content": user_content})

        wire_msgs = compact_vision_messages(self.messages, self.planner.max_vision_turns)

        if self._tools_supported:
            tools = planner_tools(allow_shell=self.planner.allow_shell, allow_applescript=self.planner.allow_applescript)
            res = vlm.chat_tools(self.planner.ep, wire_msgs, tools, tool_choice="auto", max_tokens=1200)
            if res.tools_unsupported:
                self._tools_supported = False
            plan = parse_tool_plan(res)
            if plan is not None:
                if res.tool_calls and not res.tools_unsupported:
                    tc = res.tool_calls[0]
                    self.messages.append({
                        "role": "assistant",
                        "content": res.content or None,
                        "tool_calls": [{
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False)},
                        }],
                    })
                    self._pending_tool_call_id = tc.id
                    self._pending_tool_name = tc.name
                else:
                    self.messages.append({"role": "assistant", "content": res.content})
                return plan
            # Model returned plain text without calling a tool -> ask once to return JSON or tool call
            self.messages.append({"role": "assistant", "content": res.content})
            self.messages.append({"role": "user", "content": "Please call the `act`, `request_vision`, or `finish` tool (or reply with the JSON object only)."})
            res2 = vlm.chat_tools(self.planner.ep, compact_vision_messages(self.messages, self.planner.max_vision_turns), tools, tool_choice="auto", max_tokens=1200)
            plan2 = parse_tool_plan(res2)
            if plan2 is not None:
                if res2.tool_calls and not res2.tools_unsupported:
                    tc = res2.tool_calls[0]
                    self.messages.append({
                        "role": "assistant",
                        "content": res2.content or None,
                        "tool_calls": [{
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False)},
                        }],
                    })
                    self._pending_tool_call_id = tc.id
                    self._pending_tool_name = tc.name
                else:
                    self.messages.append({"role": "assistant", "content": res2.content})
                return plan2
            # If the model clearly answered in natural language with no tool call, treat as done
            return Plan("done", [], thought=res2.content[:200], raw=res2.content, summary=res2.content)

        # JSON mode (explicit `FASTCUA_PLANNER_MODE=json` or server without tool calling)
        raw = vlm.chat(self.planner.ep, wire_msgs, max_tokens=1200, json_mode=True)
        try:
            plan = parse_plan(raw)
            self.messages.append({"role": "assistant", "content": raw})
            return plan
        except Exception as e:
            self.messages.append({"role": "assistant", "content": raw})
            self.messages.append({"role": "user", "content": f"Invalid JSON ({e}). Reply with the JSON object only."})
            raw2 = vlm.chat(self.planner.ep, compact_vision_messages(self.messages, self.planner.max_vision_turns), max_tokens=1200, json_mode=True)
            plan2 = parse_plan(raw2)
            self.messages.append({"role": "assistant", "content": raw2})
            return plan2


class Planner:
    supports_session = True

    def __init__(
        self,
        ep: ModelEndpoint,
        max_side: int = 1280,
        *,
        mode: str = "auto",
        max_vision_turns: int = 2,
        allow_shell: bool = False,
        allow_applescript: bool = True,
    ):
        self.ep = ep
        self.max_side = max_side
        self.mode = (mode or "auto").strip().lower()
        self.max_vision_turns = max(1, int(max_vision_turns))
        self.allow_shell = allow_shell
        self.allow_applescript = allow_applescript

    def start_session(self, task: str) -> PlannerSession:
        return PlannerSession(self, task)

    def plan(
        self,
        task: str,
        frame: Frame | None,
        app_info: dict,
        ax_summary: str,
        history: list[str],
        *,
        ocr_summary: str = "",
        som_summary: str = "",
        som_nodes: list | None = None,
        script_hint: str = "",
        include_image: bool = True,
    ) -> Plan:
        if not self.ep.enabled:
            raise RuntimeError("Planner model not configured: set FASTCUA_PLANNER_MODEL (+ BASE_URL / API_KEY)")
        ctx = _build_obs_text(
            task, app_info, ax_summary, history,
            ocr_summary=ocr_summary, som_summary=som_summary,
            script_hint=script_hint, include_image=include_image, multi_turn=False,
        ) + "\n\nReturn the JSON now."
        if include_image and frame is not None:
            img = frame.resized(self.max_side)
            if som_nodes:
                img = vlm.annotate_som(img, som_nodes)
            user_content: list[dict] | str = [vlm.image_part(img), {"type": "text", "text": ctx}]
        else:
            user_content = ctx
        sys_prompt = (
            PLANNER_SYSTEM
            + (_APPLESCRIPT_ADDON if self.allow_applescript else "")
            + (_SHELL_ADDON if self.allow_shell else "")
        )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        if self.mode in ("auto", "tools"):
            res = vlm.chat_tools(
                self.ep, msgs,
                planner_tools(allow_shell=self.allow_shell, allow_applescript=self.allow_applescript),
                tool_choice="auto", max_tokens=1200,
            )
            parsed = parse_tool_plan(res)
            if parsed is not None:
                return parsed
        raw = vlm.chat(self.ep, msgs, max_tokens=1200, json_mode=True)
        try:
            return parse_plan(raw)
        except Exception as e:  # one repair attempt
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Invalid JSON ({e}). Reply with the JSON object only."}]
            raw = vlm.chat(self.ep, msgs, max_tokens=1200, json_mode=True)
            return parse_plan(raw)
