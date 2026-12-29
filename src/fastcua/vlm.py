"""OpenAI-compatible chat client (keep-alive) + family-aware GUI grounding & SoM overlay."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import re
import threading
from typing import Iterator

import httpx

from .config import ModelEndpoint
from .geometry import Frame, Rect

_clients: dict[str, httpx.Client] = {}
_lock = threading.Lock()


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = ""


@dataclass(frozen=True)
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict = field(default_factory=dict)
    tools_unsupported: bool = False


def _client(ep: ModelEndpoint) -> httpx.Client:
    # persistent connection: saves TCP+TLS handshake (~50-300ms) on every call
    key = f"{ep.base_url}|{ep.api_key}"
    with _lock:
        c = _clients.get(key)
        if c is None:
            headers = {"Content-Type": "application/json"}
            if ep.api_key:
                headers["Authorization"] = f"Bearer {ep.api_key}"
            c = httpx.Client(base_url=ep.base_url.rstrip("/"), headers=headers, timeout=ep.timeout, http2=False)
            _clients[key] = c
        return c


def image_part_b64(jpeg_bytes: bytes, mime: str = "image/jpeg") -> dict:
    b64 = base64.b64encode(jpeg_bytes).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def image_part(frame: Frame, quality: int = 80) -> dict:
    return image_part_b64(frame.encode_jpeg(quality))


def _extract_content(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _parse_tool_calls(msg: dict) -> list[ToolCall]:
    out: list[ToolCall] = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", "")
        if isinstance(raw_args, dict):
            args_dict = raw_args
            raw_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_str = str(raw_args or "")
            try:
                parsed = json.loads(raw_str) if raw_str.strip() else {}
                args_dict = parsed if isinstance(parsed, dict) else {}
            except Exception:
                args_dict = {}
        out.append(ToolCall(
            id=str(tc.get("id") or f"call_{i + 1}"),
            name=name,
            arguments=args_dict,
            raw_arguments=raw_str,
        ))
    return out


def chat(ep: ModelEndpoint, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.0,
         json_mode: bool = False, extra: dict | None = None) -> str:
    body = {"model": ep.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if extra:
        body.update(extra)
    r = _client(ep).post("/chat/completions", json=body)
    if r.status_code == 400 and json_mode:  # some servers don't support response_format
        body.pop("response_format", None)
        r = _client(ep).post("/chat/completions", json=body)
    r.raise_for_status()
    data = r.json()
    choices = (data.get("choices") or []) if isinstance(data, dict) else []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"VLM response missing choices: {str(data)[:200]}")
    msg = choices[0].get("message") or {}
    return _extract_content(msg)


def chat_stream(
    ep: ModelEndpoint,
    messages: list[dict],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    extra: dict | None = None,
) -> Iterator[str]:
    """Stream text deltas from an OpenAI-compatible /chat/completions endpoint over keep-alive HTTP.

    Falls back gracefully if the server returns a non-streaming JSON body.
    """
    body: dict = {
        "model": ep.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if extra:
        body.update(extra)
    with _client(ep).stream("POST", "/chat/completions", json=body) as r:
        r.raise_for_status()
        ctype = (r.headers.get("content-type") or "").lower()
        if "text/event-stream" not in ctype and "application/json" in ctype:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
            choices = (data.get("choices") or []) if isinstance(data, dict) else []
            if choices and isinstance(choices[0], dict):
                txt = _extract_content(choices[0].get("message") or {})
                if txt:
                    yield txt
            return
        for raw_line in r.iter_lines():
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except Exception:
                continue
            choices = (chunk.get("choices") or []) if isinstance(chunk, dict) else []
            if not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta") or choices[0].get("message") or {}
            content = delta.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            if content:
                yield str(content)


def chat_tools(
    ep: ModelEndpoint,
    messages: list[dict],
    tools: list[dict],
    *,
    tool_choice: str | dict | None = "auto",
    max_tokens: int = 1200,
    temperature: float = 0.0,
    extra: dict | None = None,
) -> ChatResult:
    """OpenAI-compatible tool-calling chat with graceful fallback if server rejects `tools`."""
    body: dict = {
        "model": ep.model,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if extra:
        body.update(extra)
    r = _client(ep).post("/chat/completions", json=body)
    # Some OpenAI-compatible servers reject `tool_choice` string/object or `tools` entirely.
    if r.status_code in (400, 422) and tool_choice is not None:
        body.pop("tool_choice", None)
        r = _client(ep).post("/chat/completions", json=body)
    if r.status_code in (400, 422):
        # Fallback to plain JSON chat so any model without tool-calling still works seamlessly.
        fallback_text = chat(ep, messages, max_tokens=max_tokens, temperature=temperature, json_mode=True, extra=extra)
        return ChatResult(content=fallback_text, tool_calls=[], raw_message={"role": "assistant", "content": fallback_text}, tools_unsupported=True)
    r.raise_for_status()
    data = r.json()
    choices = (data.get("choices") or []) if isinstance(data, dict) else []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"VLM response missing choices: {str(data)[:200]}")
    msg = choices[0].get("message") or {}
    return ChatResult(
        content=_extract_content(msg),
        tool_calls=_parse_tool_calls(msg),
        raw_message=msg,
        tools_unsupported=False,
    )


# ---------------- grounding ----------------

@dataclass(frozen=True)
class GroundResult:
    x: float
    y: float
    conf: float
    raw: str = ""
    zoomed: bool = False


def detect_family(model_name: str | None, family: str = "auto") -> str:
    f = (family or "auto").strip().lower()
    if f and f != "auto":
        return f
    m = (model_name or "").lower().replace("_", "-")
    if "ui-tars" in m or "uitars" in m:
        return "ui-tars"
    if "qwen2.5-vl" in m or "qwen2.5vl" in m or "qwen2-vl" in m:
        return "qwen2.5-vl"
    if "qwen3-vl" in m or "qwen3vl" in m:
        return "qwen3-vl"
    if "seeclick" in m:
        return "seeclick"
    return "generic"


def effective_coord_mode(coord_mode: str, family: str) -> str:
    cm = (coord_mode or "auto").strip().lower()
    if cm and cm != "auto":
        return cm
    if family == "qwen2.5-vl":
        return "abs"
    if family == "seeclick":
        return "rel1"
    return "rel1000"


GROUND_SYSTEM = (
    "You are a GUI grounding model. Given a screenshot and a description of a UI element, "
    "output the point to click on that element. Reply with ONLY two integers: x y. "
    "If the element is not visible, reply NONE."
)

_FAMILY_SYSTEMS = {
    "ui-tars": (
        "You are a GUI grounding agent. Given a screenshot and target description, locate the element.\n"
        "Output ONLY: Action: click(start_box='<|box_start|>(x,y)<|box_end|>') using 0-1000 normalized coordinates.\n"
        "If not visible, reply NONE."
    ),
    "qwen2.5-vl": (
        "You are a GUI grounding model. Locate the target UI element in the screenshot.\n"
        'Reply ONLY with JSON containing image pixel coordinates: {"point_2d": [x, y]} or {"bbox_2d": [x1, y1, x2, y2]}.\n'
        "If not visible, reply NONE."
    ),
    "qwen3-vl": (
        "You are a GUI grounding model. Locate the target UI element in the screenshot.\n"
        'Reply ONLY with JSON using 0-1000 normalized coordinates: {"point_2d": [x, y]} or {"bbox_2d": [x1, y1, x2, y2]}.\n'
        "If not visible, reply NONE."
    ),
    "seeclick": (
        "Locate the target UI element in the screenshot.\n"
        "Reply ONLY with normalized 0.0-1.0 coordinates (x, y), or NONE if not visible."
    ),
}


def ground_prompt(target: str, frame: Frame, coord_mode: str) -> str:
    if coord_mode == "abs":
        spec = f"Coordinates are pixels in this {frame.width}x{frame.height} image."
    elif coord_mode == "rel1":
        spec = "Coordinates are normalized floats in 0.0-1.0 (x from left, y from top)."
    else:
        spec = "Coordinates are normalized to 0-1000 (x from left, y from top)."
    return f"{spec}\nElement: {target}"


_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_STRUCTURED_PATTERNS = (
    re.compile(r"(?:start_box|point)\s*=\s*['\"]?[^0-9\-\[]*([\[\(]?[\d\.\-\s,]+[\]\)]?)", re.I),
    re.compile(r"<point>\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*</point>", re.I),
    re.compile(r"<\|box_start\|>\s*[\(\[]?\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)(?:\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?))?\s*[\)\]]?\s*<\|box_end\|>", re.I),
    re.compile(r'"(?:point_2d|bbox_2d|box|point)"\s*:\s*\[([^\]]+)\]', re.I),
)


def parse_point(text: str) -> tuple[float, float] | None:
    """Accepts 'x y', '(x,y)', UI-TARS '<|box_start|>(x,y)<|box_end|>', Qwen '{"bbox_2d":[...]}'/'{"point_2d":[...]}', etc."""
    res = _parse_point_kind(text)
    return (res[0], res[1]) if res is not None else None


def _parse_point_kind(text: str) -> tuple[float, float, float] | None:
    """Returns (x, y, base_confidence) or None."""
    if not text:
        return None
    low = text.strip().lower()
    if low == "none" or re.search(r"\b(?:none|not\s+visible|not\s+found)\b", low):
        if not any(p.search(text) for p in _STRUCTURED_PATTERNS):
            return None

    for pat in _STRUCTURED_PATTERNS:
        m = pat.search(text)
        if m:
            snippet = " ".join(g for g in m.groups() if g is not None)
            nums = [float(n) for n in _NUM.findall(snippet)]
            if len(nums) >= 4:
                x1, y1, x2, y2 = nums[:4]
                return ((x1 + x2) / 2, (y1 + y2) / 2, 0.78)
            if len(nums) >= 2:
                return (nums[0], nums[1], 0.74)

    # Prefer explicit (x, y) / [x, y] pairs over stray numbered list prefixes ("1. (500, 300)").
    m_pair = re.search(
        r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)"
        r"(?:\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?))?\s*[\)\]]",
        text,
    )
    if m_pair:
        nums = [float(g) for g in m_pair.groups() if g is not None]
        if len(nums) >= 4:
            x1, y1, x2, y2 = nums[:4]
            return ((x1 + x2) / 2, (y1 + y2) / 2, 0.78)
        if len(nums) >= 2:
            return (nums[0], nums[1], 0.74)

    # Drop list prefixes ("1. 500 300") and identifiers ("bbox_2d") before bare-number fallback.
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    cleaned = re.sub(r"[A-Za-z_][A-Za-z_0-9]*", " ", cleaned)
    nums = [float(n) for n in _NUM.findall(cleaned)]
    if len(nums) >= 4 and ("box" in low or len(nums) == 4):
        x1, y1, x2, y2 = nums[:4]
        return ((x1 + x2) / 2, (y1 + y2) / 2, 0.78)
    if len(nums) >= 2:
        return (nums[0], nums[1], 0.70)
    return None


def _to_screen_pt(pt: tuple[float, float, float], frame: Frame, coord_mode: str, raw: str, *, zoomed: bool = False) -> GroundResult | None:
    x, y, conf = pt
    if coord_mode == "abs":
        if not (0 <= x <= frame.width and 0 <= y <= frame.height):
            return None
        sx, sy = frame.to_screen(x, y)
    elif coord_mode == "rel1":
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        sx, sy = frame.to_screen(x * frame.width, y * frame.height)
    else:
        # Handle models that return normalized 0..1 floats even when asked for 0..1000
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and ("." in raw and (0.0 < x < 1.0 or 0.0 < y < 1.0)):
            sx, sy = frame.to_screen(x * frame.width, y * frame.height)
        elif not (0 <= x <= 1000 and 0 <= y <= 1000):
            return None
        else:
            sx, sy = frame.rel1000_to_screen(x, y)
    return GroundResult(sx, sy, 0.86 if zoomed else conf, raw=raw, zoomed=zoomed)


def ground_detailed(
    ep: ModelEndpoint,
    frame: Frame,
    target: str,
    coord_mode: str = "auto",
    *,
    family: str = "auto",
) -> GroundResult | None:
    """Family-aware GUI grounding returning screen points + confidence."""
    fam = detect_family(ep.model, family)
    cm = effective_coord_mode(coord_mode, fam)
    sys_prompt = _FAMILY_SYSTEMS.get(fam, GROUND_SYSTEM)
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [image_part(frame), {"type": "text", "text": ground_prompt(target, frame, cm)}]},
    ]
    out = chat(ep, msgs, max_tokens=64 if fam == "ui-tars" else 48)
    parsed = _parse_point_kind(out)
    if parsed is None:
        return None
    return _to_screen_pt(parsed, frame, cm, out)


def ground(
    ep: ModelEndpoint,
    frame: Frame,
    target: str,
    coord_mode: str = "rel1000",
    *,
    family: str = "auto",
) -> tuple[float, float] | None:
    """Returns screen points or None (backwards-compatible tuple wrapper)."""
    res = ground_detailed(ep, frame, target, coord_mode, family=family)
    return (res.x, res.y) if res is not None else None


def ground_with_zoom(
    ep: ModelEndpoint,
    full_frame: Frame,
    target: str,
    *,
    max_side: int = 1280,
    coord_mode: str = "auto",
    family: str = "auto",
    zoom_crop: bool = True,
    ax_nodes: list | None = None,
) -> GroundResult | None:
    """Coarse-to-fine grounding: zoom into an un-downscaled crop around stage-1 hit when downscaled.

    Skips stage-2 zoom if stage-1 already lands cleanly inside an enabled, reasonably sized interactive AX control.
    """
    coarse_in = full_frame.resized(max_side)
    stage1 = ground_detailed(ep, coarse_in, target, coord_mode, family=family)
    if stage1 is None:
        return None
    if ax_nodes:
        skip_roles = {"AXStaticText", "AXGroup", "AXScrollArea", "AXWindow", "AXWebArea"}
        sr = full_frame.screen_rect
        vis_area = max(1.0, sr.w * sr.h)
        for n in ax_nodes:
            r = getattr(n, "rect", None)
            if (r is not None and getattr(n, "enabled", True) and getattr(n, "role", "") not in skip_roles
                    and r.w >= 22 and r.h >= 18 and (r.w * r.h) <= 0.20 * vis_area
                    and r.contains(stage1.x, stage1.y)):
                return GroundResult(r.cx, r.cy, max(stage1.conf, 0.86), raw=stage1.raw, zoomed=False)
    need_zoom = (
        zoom_crop
        and max(full_frame.width, full_frame.height) > max_side * 1.25
    )
    if not need_zoom:
        return stage1
    sr = full_frame.screen_rect
    cw = max(200.0, sr.w * 0.36)
    ch = max(160.0, sr.h * 0.36)
    crop_r = Rect(stage1.x - cw / 2, stage1.y - ch / 2, cw, ch).intersect(sr)
    if crop_r is None or crop_r.w < 40 or crop_r.h < 40:
        return stage1
    try:
        patch = full_frame.crop_screen(crop_r).resized(max_side)
        stage2 = ground_detailed(ep, patch, target, coord_mode, family=family)
    except Exception:
        return stage1
    if stage2 is None:
        return stage1
    return GroundResult(stage2.x, stage2.y, max(stage2.conf, 0.86), raw=stage2.raw, zoomed=True)


def annotate_som(frame: Frame, nodes: list) -> Frame:
    """Return a copy of `frame` overlaid with numbered Set-of-Mark boxes (never mutates input).

    Each item may be an `AXNode`/`Rect` (numbered 1..N) or `(idx, item)` to preserve global IDs.
    """
    if not nodes:
        return frame
    import cv2

    img = frame.image.copy()
    h, w = img.shape[:2]
    palette = (
        (255, 88, 36),   # vivid orange
        (36, 170, 255),  # sky blue
        (52, 200, 90),   # green
        (230, 60, 170),  # magenta
        (240, 180, 20),  # gold
    )
    for pos, entry in enumerate(nodes, 1):
        if isinstance(entry, tuple) and len(entry) == 2:
            idx, item = entry
        else:
            idx, item = pos, entry
        r = getattr(item, "rect", item)
        if r is None:
            continue
        x0_f, y0_f = frame.from_screen(r.x, r.y)
        x1_f, y1_f = frame.from_screen(r.x + r.w, r.y + r.h)
        x0, y0 = max(0, min(w - 2, int(round(x0_f)))), max(0, min(h - 2, int(round(y0_f))))
        x1, y1 = max(x0 + 2, min(w - 1, int(round(x1_f)))), max(y0 + 2, min(h - 1, int(round(y1_f))))
        color = palette[(int(idx) - 1) % len(palette)]
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)

        tag = str(idx)
        scale = 0.42 if w <= 1400 else 0.52
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        bw, bh = tw + 6, th + baseline + 3
        bx = min(max(0, x0), max(0, w - bw))
        if y0 - bh >= 0:
            by = y0 - bh
        elif (y1 - y0) <= 36 and y1 + bh + 1 <= h:
            by = y1 + 1  # place below small top-edge icons so the icon stays visible
        else:
            by = min(h - bh, y0)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, -1)
        cv2.putText(img, tag, (bx + 3, by + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return Frame(img, frame.origin_x, frame.origin_y, frame.px_per_pt, frame.ts, frame.px_per_pt_y)
