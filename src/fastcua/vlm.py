"""OpenAI-compatible chat client (keep-alive) + GUI grounding output parsing."""
from __future__ import annotations

import base64
import re
import threading

import httpx

from .config import ModelEndpoint
from .geometry import Frame

_clients: dict[str, httpx.Client] = {}
_lock = threading.Lock()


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


def image_part(frame: Frame, quality: int = 80) -> dict:
    b64 = base64.b64encode(frame.encode_jpeg(quality)).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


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
    msg = r.json()["choices"][0]["message"]
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


# ---------------- grounding ----------------

GROUND_SYSTEM = (
    "You are a GUI grounding model. Given a screenshot and a description of a UI element, "
    "output the point to click on that element. Reply with ONLY two integers: x y. "
    "If the element is not visible, reply NONE."
)


def ground_prompt(target: str, frame: Frame, coord_mode: str) -> str:
    if coord_mode == "abs":
        spec = f"Coordinates are pixels in this {frame.width}x{frame.height} image."
    else:
        spec = "Coordinates are normalized to 0-1000 (x from left, y from top)."
    return f"{spec}\nElement: {target}"


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_point(text: str) -> tuple[float, float] | None:
    """Accepts 'x y', '(x,y)', UI-TARS 'click(start_box=...)', Qwen '{"bbox_2d":[x1,y1,x2,y2]}', etc."""
    if not text or "none" in text.lower()[:12]:
        return None
    # drop identifiers first so digits inside keys like "bbox_2d" aren't read as coordinates
    nums = [float(n) for n in _NUM.findall(re.sub(r"[A-Za-z_][A-Za-z_0-9]*", " ", text))]
    if len(nums) >= 4 and ("box" in text.lower() or len(nums) == 4):
        x1, y1, x2, y2 = nums[:4]
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    if len(nums) >= 2:
        return (nums[0], nums[1])
    return None


def ground(ep: ModelEndpoint, frame: Frame, target: str, coord_mode: str = "rel1000") -> tuple[float, float] | None:
    """Returns screen points or None."""
    msgs = [
        {"role": "system", "content": GROUND_SYSTEM},
        {"role": "user", "content": [image_part(frame), {"type": "text", "text": ground_prompt(target, frame, coord_mode)}]},
    ]
    out = chat(ep, msgs, max_tokens=24)  # tiny output => decode time ~ tens of ms
    pt = parse_point(out)
    if pt is None:
        return None
    x, y = pt
    if coord_mode == "abs":
        if not (0 <= x <= frame.width and 0 <= y <= frame.height):
            return None
        return frame.to_screen(x, y)
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return frame.rel1000_to_screen(x, y)
