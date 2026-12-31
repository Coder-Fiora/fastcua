"""Zero-dependency Chromium DevTools Protocol (CDP) client for fast browser automation.

Connects to a locally running Chrome / Edge / Arc / Brave instance started with
`--remote-debugging-port=9222` (or 9229) using only Python stdlib (`socket`, `urllib.request`,
`hashlib`, `base64`, `struct`, `json`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import socket
import struct
import urllib.parse
import urllib.request
from typing import Any


DEFAULT_PORTS = (9222, 9229)
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

DANGEROUS_JS = re.compile(
    r"(?:\bdocument\.cookie\b|\blocalStorage\b|\bsessionStorage\b|"
    r"\bfetch\s*\(|\bXMLHttpRequest\b|\bnavigator\.sendBeacon\b|"
    r"\bwindow\.open\s*\([^)]*javascript:)",
    re.I,
)


def looks_dangerous_cdp(op: str, payload: str = "") -> bool:
    if op == "eval" and payload and DANGEROUS_JS.search(payload):
        return True
    if op == "navigate" and payload.strip().lower().startswith(("javascript:", "file:")):
        return True
    return False


def discover_tabs(port: int | None = None, timeout_s: float = 1.5) -> tuple[int | None, list[dict[str, Any]]]:
    """Query CDP HTTP `/json/list` to find open browser page targets."""
    ports = (int(port),) if port else DEFAULT_PORTS
    for p in ports:
        try:
            url = f"http://127.0.0.1:{p}/json/list"
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            if isinstance(data, list):
                pages = [
                    t for t in data
                    if isinstance(t, dict) and t.get("type") == "page" and t.get("webSocketDebuggerUrl")
                ]
                return p, pages
        except Exception:
            continue
    return None, []


class _SimpleWS:
    """Minimal RFC 6455 client-side WebSocket for localhost CDP JSON-RPC."""

    def __init__(self, ws_url: str, timeout_s: float = 10.0):
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        self.sock = socket.create_connection((host, port), timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed early")
            buf += chunk
        header_bytes, self._extra = buf.split(b"\r\n\r\n", 1)
        header_txt = header_bytes.decode("latin1")
        if " 101 " not in header_txt.splitlines()[0]:
            raise ConnectionError(f"CDP WebSocket handshake failed: {header_txt.splitlines()[0]}")
        expected = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        if expected not in header_txt:
            raise ConnectionError("CDP WebSocket accept key mismatch")

    def _read_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._extra:
            take = min(n, len(self._extra))
            out.extend(self._extra[:take])
            self._extra = self._extra[take:]
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise ConnectionError("CDP WebSocket closed unexpectedly")
            out.extend(chunk)
        return bytes(out)

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])  # FIN=1, opcode=1 (text)
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def readable(self, timeout: float) -> bool:
        import select
        return bool(self._extra or select.select([self.sock], [], [], timeout)[0])

    def recv_text(self) -> str:
        fragments: list[bytes] = []
        in_text = False
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask_key = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # close
                raise ConnectionError("CDP WebSocket closed by peer")
            if opcode == 0x9:  # ping -> pong
                pong = bytearray([0x8A, 0x80 | min(len(data), 125)])
                pm = os.urandom(4)
                pong.extend(pm)
                pong.extend(bytes(b ^ pm[i & 3] for i, b in enumerate(data[:125])))
                self.sock.sendall(bytes(pong))
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x1:  # text start
                if fin:
                    return data.decode("utf-8", "replace")
                fragments = [data]
                in_text = True
                continue
            if opcode == 0x0:  # continuation
                if not in_text:
                    continue
                fragments.append(data)
                if fin:
                    return b"".join(fragments).decode("utf-8", "replace")
                continue
            if fin:
                fragments = []
                in_text = False

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass

    def __enter__(self) -> "_SimpleWS":
        return self

    def __exit__(self, *_a) -> None:
        self.close()


class CDPClient:
    """Short-lived CDP session over a single page target."""

    def __init__(self, ws_url: str, timeout_s: float = 10.0):
        self.ws = _SimpleWS(ws_url, timeout_s=timeout_s)
        self._id = 0

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        req_id = self._id
        self.ws.send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv_text())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result") or {}

    def eval_js(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": True,
        })
        if "exceptionDetails" in res:
            desc = (res["exceptionDetails"].get("exception") or {}).get("description") or str(res["exceptionDetails"])
            raise RuntimeError(f"JS exception: {desc}")
        return (res.get("result") or {}).get("value")

    def close(self) -> None:
        self.ws.close()

    def __enter__(self) -> "CDPClient":
        return self

    def __exit__(self, *_a) -> None:
        self.close()


_DOM_EXTRACT_JS = r"""(() => {
  const els = Array.from(document.querySelectorAll(
    'a, button, input, textarea, select, [role="button"], [role="link"], [role="tab"], [contenteditable="true"]'
  ));
  const out = [];
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    if (r.bottom < 0 || r.top > window.innerHeight + 200) continue;
    const tag = el.tagName.toLowerCase();
    const text = (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('title') || '').trim().replace(/\s+/g, ' ').slice(0, 80);
    let sel = tag;
    if (el.id) sel = '#' + CSS.escape(el.id);
    else if (el.getAttribute('name')) sel = tag + '[name="' + el.getAttribute('name').replace(/"/g, '\\"') + '"]';
    else if (el.getAttribute('aria-label')) sel = tag + '[aria-label="' + el.getAttribute('aria-label').replace(/"/g, '\\"') + '"]';
    if (!text && !el.id && tag !== 'input' && tag !== 'textarea') continue;
    out.push({tag, text, selector: sel, x: Math.round(r.left + r.width/2), y: Math.round(r.top + r.height/2)});
    if (out.length >= 60) break;
  }
  return {title: document.title, url: location.href, elements: out};
})()"""


def _js_click(selector: str = "", text: str = "") -> str:
    return f"""(() => {{
  const sel = {json.dumps(selector)};
  const txt = {json.dumps(text)}.toLowerCase().trim();
  let el = sel ? document.querySelector(sel) : null;
  if (!el && txt) {{
    const cands = Array.from(document.querySelectorAll('a,button,input,textarea,select,[role="button"],[role="link"],[role="tab"]'));
    el = cands.find(e => ((e.innerText || e.value || e.getAttribute('aria-label') || '').trim().toLowerCase() === txt))
      || cands.find(e => ((e.innerText || e.value || e.getAttribute('aria-label') || '').trim().toLowerCase().includes(txt)));
  }}
  if (!el) return {{ok: false, error: 'element not found'}};
  el.scrollIntoView({{block: 'center', inline: 'center'}});
  el.click();
  return {{ok: true, tag: el.tagName.toLowerCase(), text: (el.innerText || el.value || '').trim().slice(0, 60)}};
}})()"""


def _js_type(selector: str, value: str, label: str = "") -> str:
    return f"""(() => {{
  const sel = {json.dumps(selector)};
  const lbl = {json.dumps(label)}.toLowerCase().trim();
  const val = {json.dumps(value)};
  let el = sel ? document.querySelector(sel) : null;
  if (!el && lbl) {{
    const cands = Array.from(document.querySelectorAll('input,textarea,[contenteditable="true"]'));
    el = cands.find(e => ((e.getAttribute('aria-label') || e.getAttribute('placeholder') || e.getAttribute('name') || '').toLowerCase().includes(lbl)));
  }}
  if (!el) return {{ok: false, error: 'input not found'}};
  el.focus();
  if (el.isContentEditable) {{
    el.textContent = val;
  }} else {{
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) setter.call(el, val);
    else el.value = val;
  }}
  el.dispatchEvent(new Event('input', {{bubbles: true}}));
  el.dispatchEvent(new Event('change', {{bubbles: true}}));
  return {{ok: true, tag: el.tagName.toLowerCase()}};
}})()"""


def parse_cdp_command(raw: str) -> dict[str, Any]:
    """Parse a CDP command from either JSON dict string or concise `op arg` syntax."""
    s = (raw or "").strip()
    if not s:
        return {"op": "dom"}
    if s.startswith("{"):
        d = json.loads(s)
        if not isinstance(d, dict):
            raise ValueError("CDP JSON payload must be an object")
        return d
    parts = s.split(None, 1)
    op = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if op == "navigate":
        return {"op": "navigate", "url": arg}
    if op == "eval":
        return {"op": "eval", "expression": arg}
    if op == "click":
        if arg.startswith(("#", ".", "[", "a[", "button[", "input[")):
            return {"op": "click", "selector": arg}
        return {"op": "click", "text": arg}
    return {"op": op, "arg": arg}


def run_cdp(
    op: str = "dom",
    *,
    selector: str = "",
    text: str = "",
    value: str = "",
    url: str = "",
    expression: str = "",
    port: int | None = None,
    tab_index: int = 0,
    timeout_s: float = 10.0,
) -> tuple[bool, str]:
    """Execute a high-level CDP browser action on a local Chromium instance."""
    op_low = (op or "dom").strip().lower()
    found_port, tabs = discover_tabs(port=port, timeout_s=min(timeout_s, 2.0))
    if found_port is None:
        target_desc = f"127.0.0.1:{int(port)}" if port else "127.0.0.1:9222/9229"
        hint_port = int(port) if port else 9222
        return False, (
            f"No local Chromium CDP port found on {target_desc}. "
            f"Launch Chrome with `--remote-debugging-port={hint_port}` to enable CDP."
        )
    if op_low == "tabs":
        summary = [{"index": i, "title": t.get("title", ""), "url": t.get("url", "")} for i, t in enumerate(tabs)]
        return True, json.dumps({"port": found_port, "tabs": summary}, ensure_ascii=False)
    if not tabs:
        return False, f"CDP port {found_port} is open, but no debuggable page tabs were found"
    idx = max(0, min(int(tab_index), len(tabs) - 1))
    ws_url = tabs[idx]["webSocketDebuggerUrl"]

    if op_low == "navigate":
        if not url:
            return False, "cdp navigate requires url"
        from .cdp_live import normalize_page_url
        want_norm = normalize_page_url(url)
        for i, t in enumerate(tabs):
            if normalize_page_url(str(t.get("url") or "")) == want_norm:
                tid = str(t.get("id") or "")
                if tid:
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{found_port}/json/activate/{tid}", timeout=1.0).read()
                    except Exception as e:
                        _, fresh_tabs = discover_tabs(port=found_port, timeout_s=1.0)
                        front_id = str(fresh_tabs[0].get("id") or "") if fresh_tabs else ""
                        if front_id != tid:
                            return False, f"failed to activate existing tab #{i} for {url}: {e}"
                return True, f"reused existing tab #{i} for {url}"

    try:
        with CDPClient(ws_url, timeout_s=timeout_s) as client:
            if op_low == "navigate":
                client.call("Page.enable")
                nav_res = client.call("Page.navigate", {"url": url})
                if isinstance(nav_res, dict) and nav_res.get("errorText"):
                    return False, f"cdp navigate failed: {nav_res['errorText']}"
                return True, f"navigated tab #{idx} to {url}"
            if op_low == "dom":
                data = client.eval_js(_DOM_EXTRACT_JS)
                return True, json.dumps(data, ensure_ascii=False)[:2400]
            if op_low == "text":
                txt = client.eval_js("(document.body && document.body.innerText || '').slice(0, 2400)")
                return True, str(txt or "")
            if op_low == "click":
                res = client.eval_js(_js_click(selector=selector, text=text))
                if isinstance(res, dict) and res.get("ok"):
                    return True, f"clicked {res.get('tag')} {res.get('text', '')!r}"
                return False, f"cdp click failed: {(res or {}).get('error', 'unknown')}"
            if op_low == "type":
                res = client.eval_js(_js_type(selector=selector, value=value, label=text))
                if isinstance(res, dict) and res.get("ok"):
                    return True, f"typed into {res.get('tag')}"
                return False, f"cdp type failed: {(res or {}).get('error', 'unknown')}"
            if op_low == "eval":
                if not expression:
                    return False, "cdp eval requires expression"
                val = client.eval_js(expression)
                out = json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val
                return True, out[:1600]
            return False, f"unsupported cdp op: {op_low!r} (use tabs|dom|text|click|type|navigate|eval)"
    except Exception as e:
        return False, f"cdp error: {e}"
