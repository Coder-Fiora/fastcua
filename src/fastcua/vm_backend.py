"""Lightweight local VM backend (`--backend vm` + `fastcua vm-agent`).

Built for macOS guest VMs (Apple Virtualization.framework via `lume` / `tart` CLI auto-IP
discovery) running `fastcua vm-agent`. Other guest OSes can interoperate by implementing
the same 3 HTTP endpoints (`GET /health`, `GET /frame`, `POST /act`).
"""
from __future__ import annotations

import hmac
import json
import platform
import shutil
from collections import OrderedDict
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Mapping
from urllib.parse import parse_qs, urlparse

import httpx
import numpy as np

from .geometry import Frame

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_loopback_host(host: str) -> bool:
    return (host or "").strip().lower() in _LOOPBACK_HOSTS


def _decode_jpeg(raw: bytes) -> np.ndarray:
    """Decode JPEG bytes to RGB uint8 ndarray matching Frame.image convention."""
    try:
        import cv2
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        pass
    from io import BytesIO
    from PIL import Image
    return np.asarray(Image.open(BytesIO(raw)).convert("RGB")).copy()


def discover_vm_ip(vm_name: str, provider: str = "auto") -> str | None:
    """Resolve a local VM's IP address using `lume` or `tart` CLI if installed."""
    name = (vm_name or "").strip()
    if not name:
        return None

    providers = ("lume", "tart") if provider == "auto" else (provider,)
    for prov in providers:
        if prov == "lume" and shutil.which("lume"):
            try:
                proc = subprocess.run(
                    ["lume", "get", name, "-f", "json"],
                    capture_output=True, text=True, timeout=5,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    data = json.loads(proc.stdout)
                    if isinstance(data, list) and data:
                        data = data[0]
                    if isinstance(data, dict):
                        ip = str(data.get("ipAddress") or data.get("ip") or "").strip()
                        if ip:
                            return ip
            except Exception:
                pass
        if prov == "tart" and shutil.which("tart"):
            try:
                proc = subprocess.run(
                    ["tart", "ip", name],
                    capture_output=True, text=True, timeout=5,
                )
                if proc.returncode == 0:
                    ip = proc.stdout.strip().splitlines()[0].strip()
                    if ip:
                        return ip
            except Exception:
                pass
    return None


class VMBridgeServer:
    """Zero-dependency HTTP bridge run inside a guest VM (`fastcua vm-agent`).

    Endpoints:
      - GET  /health -> {"ok": true, "platform": ...}
      - GET  /frame?quality=75&max_side=1024 -> JPEG image bytes + X-* geometry headers
      - POST /act -> JSON action payload executed via local `Input`
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        token: str | None = None,
        capture_fn: Callable[[], Frame] | None = None,
        inp=None,
    ) -> None:
        self.host = (host or "127.0.0.1").strip()
        self.port = int(port)
        self.token = (token or "").strip() or None
        if not _is_loopback_host(self.host) and not self.token:
            raise ValueError(
                "Binding VMBridgeServer to a non-loopback address requires a non-empty auth token "
                "(pass --token or set FASTCUA_VM_TOKEN)."
            )
        self._capture_fn = capture_fn
        self._inp = inp
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._seen_lock = threading.Lock()
        self._seen_action_ids: OrderedDict[str, dict] = OrderedDict()

    def _authorized(self, headers: Mapping[str, str] | None) -> bool:
        if not self.token:
            return True
        if not headers:
            return False
        auth = ""
        for k, v in headers.items():
            if k.lower() == "authorization":
                auth = str(v or "").strip()
                break
        if not auth.lower().startswith("bearer "):
            return False
        provided = auth[7:].strip()
        return bool(provided) and hmac.compare_digest(provided, self.token)

    @staticmethod
    def _unauthorized() -> tuple[int, dict[str, str], bytes]:
        body = json.dumps({"ok": False, "error": "unauthorized"}).encode("utf-8")
        return 401, {"Content-Type": "application/json", "WWW-Authenticate": "Bearer"}, body

    def _get_capture(self) -> Frame:
        if self._capture_fn is not None:
            return self._capture_fn()
        from .capture import capture
        return capture()

    def _get_input(self):
        if self._inp is None:
            from .actions import Input
            self._inp = Input(click_hold_ms=8.0)
        return self._inp

    def handle_get(
        self,
        path: str,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urlparse(path)
        if parsed.path == "/health":
            body = json.dumps(
                {"ok": True, "platform": platform.system(), "auth_required": bool(self.token)},
                ensure_ascii=False,
            ).encode("utf-8")
            return 200, {"Content-Type": "application/json"}, body
        if parsed.path == "/auth":
            if not self._authorized(headers):
                return self._unauthorized()
            body = json.dumps({"ok": True}, ensure_ascii=False).encode("utf-8")
            return 200, {"Content-Type": "application/json"}, body
        if parsed.path == "/frame":
            if not self._authorized(headers):
                return self._unauthorized()
            try:
                qs = parse_qs(parsed.query)
                quality = int(qs.get("quality", ["75"])[0])
                max_side = int(qs.get("max_side", ["0"])[0])
                fr = self._get_capture()
                if max_side > 0:
                    fr = fr.resized(max_side)
                jpg = fr.encode_jpeg(max(30, min(95, quality)))
                resp_headers = {
                    "Content-Type": "image/jpeg",
                    "X-Origin-X": str(fr.origin_x),
                    "X-Origin-Y": str(fr.origin_y),
                    "X-Scale-X": str(fr.px_per_pt),
                    "X-Scale-Y": str(fr.scale_y),
                }
                return 200, resp_headers, jpg
            except Exception as e:
                body = json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False).encode("utf-8")
                return 500, {"Content-Type": "application/json"}, body
        body = json.dumps({"ok": False, "error": "not found"}).encode("utf-8")
        return 404, {"Content-Type": "application/json"}, body

    @staticmethod
    def _payload_fingerprint(data: dict) -> str:
        canonical = {k: v for k, v in data.items() if k != "action_id"}
        return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def handle_post(
        self,
        path: str,
        raw_body: bytes,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urlparse(path)
        if parsed.path != "/act":
            return 404, {"Content-Type": "application/json"}, json.dumps({"ok": False, "error": "not found"}).encode("utf-8")
        if not self._authorized(headers):
            return self._unauthorized()
        try:
            data = json.loads((raw_body or b"{}").decode("utf-8"))
            if not isinstance(data, dict):
                return 400, {"Content-Type": "application/json"}, json.dumps({"ok": False, "error": "payload must be a JSON object"}).encode("utf-8")
        except Exception as e:
            return 400, {"Content-Type": "application/json"}, json.dumps({"ok": False, "error": f"invalid JSON: {e}"}).encode("utf-8")

        op = str(data.get("op", ""))
        action_id = str(data.get("action_id") or "").strip()
        entry: dict | None = None
        is_owner = True
        if action_id:
            fp = self._payload_fingerprint(data)
            with self._seen_lock:
                existing = self._seen_action_ids.get(action_id)
                if existing is None:
                    entry = {
                        "state": "in_flight",
                        "hash": fp,
                        "event": threading.Event(),
                        "code": 500,
                        "body": json.dumps({"ok": False, "error": "action did not finish"}).encode("utf-8"),
                    }
                    self._seen_action_ids[action_id] = entry
                    while len(self._seen_action_ids) > 256:
                        evicted = False
                        for k, v in list(self._seen_action_ids.items()):
                            if v.get("state") != "in_flight":
                                self._seen_action_ids.pop(k, None)
                                evicted = True
                                break
                        if not evicted:
                            break
                else:
                    if existing.get("hash") != fp:
                        return (
                            409,
                            {"Content-Type": "application/json"},
                            json.dumps({"ok": False, "error": "action_id conflict: payload mismatch"}).encode("utf-8"),
                        )
                    entry = existing
                    is_owner = False
            if not is_owner and entry is not None:
                entry["event"].wait(timeout=30.0)
                with self._seen_lock:
                    st = str(entry.get("state") or "failed")
                    code = int(entry.get("code", 500))
                    body = bytes(entry.get("body") or b"")
                if st == "done":
                    try:
                        parsed_ok = json.loads(body.decode("utf-8"))
                        parsed_ok["deduplicated"] = True
                        return code, {"Content-Type": "application/json"}, json.dumps(parsed_ok).encode("utf-8")
                    except Exception:
                        pass
                return code, {"Content-Type": "application/json"}, body

        final_state = "failed"
        final_code = 500
        final_body = b""
        try:
            inp = self._get_input()
            if op == "move":
                inp.move(float(data["x"]), float(data["y"]))
            elif op == "click":
                inp.click(
                    float(data["x"]),
                    float(data["y"]),
                    str(data.get("button", "left")),
                    int(data.get("count", 1)),
                )
            elif op == "drag":
                inp.drag(
                    float(data["x1"]),
                    float(data["y1"]),
                    float(data["x2"]),
                    float(data["y2"]),
                    duration_ms=float(data.get("duration_ms", 180.0)),
                    steps=int(data.get("steps", 12)),
                )
            elif op == "scroll":
                inp.scroll(
                    float(data["x"]),
                    float(data["y"]),
                    dy=int(data.get("dy", -5)),
                    dx=int(data.get("dx", 0)),
                )
            elif op == "hotkey":
                inp.hotkey(*[str(k) for k in data.get("keys", [])])
            elif op == "type_unicode":
                inp.type_unicode(str(data.get("text", "")), chunk=int(data.get("chunk", 4)))
            elif op == "type_text":
                inp.type_text(str(data.get("text", "")), int(data.get("paste_threshold", 24)))
            else:
                final_state = "failed"
                final_code = 400
                final_body = json.dumps({"ok": False, "error": f"unknown op {op!r}"}).encode("utf-8")
                return final_code, {"Content-Type": "application/json"}, final_body
            ok_payload = {"ok": True, "op": op}
            final_state = "done"
            final_code = 200
            final_body = json.dumps(ok_payload).encode("utf-8")
            return final_code, {"Content-Type": "application/json"}, final_body
        except Exception as e:
            final_state = "failed"
            final_code = 500
            final_body = json.dumps({"ok": False, "error": str(e)}).encode("utf-8")
            return final_code, {"Content-Type": "application/json"}, final_body
        finally:
            if action_id and is_owner and entry is not None:
                with self._seen_lock:
                    entry["state"] = final_state
                    entry["code"] = final_code
                    entry["body"] = final_body
                    entry["event"].set()

    def _make_handler(self):
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _write_resp(self, code: int, headers: dict[str, str], body: bytes) -> None:
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                hdrs = dict(self.headers.items())
                self._write_resp(*bridge.handle_get(self.path, headers=hdrs))

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                hdrs = dict(self.headers.items())
                self._write_resp(*bridge.handle_post(self.path, raw, headers=hdrs))

        return _Handler

    def start_background(self) -> int:
        self._server = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        actual_port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="fc-vm-agent")
        self._thread.start()
        return actual_port

    def serve_forever(self) -> None:
        self._server = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        print(f"fastcua vm-agent listening on http://{self.host}:{self._server.server_address[1]}", flush=True)
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class VMClientBackend:
    """Host-side VM realtime backend implementing `capture()` and the full `Input` interface over HTTP."""

    def __init__(
        self,
        vm_url: str | None = None,
        *,
        vm_name: str | None = None,
        token: str | None = None,
        port: int = 8765,
        jpeg_quality: int = 75,
        max_side: int = 1024,
        click_hold_ms: float = 8.0,
        timeout_s: float = 10.0,
        allow_insecure_http: bool = False,
        on_inject=None,
    ) -> None:
        http_scheme = "http"
        if vm_url is not None:
            raw_vm_url = vm_url.strip()
            if not raw_vm_url:
                raise ValueError("vm_url cannot be empty or whitespace-only")
            parsed_raw = urlparse(raw_vm_url)
            if (parsed_raw.scheme or "").lower() not in ("http", "https") or not (parsed_raw.hostname or "").strip():
                raise ValueError(f"Invalid VM URL {vm_url!r}: expected http(s)://host[:port]")
            try:
                _ = parsed_raw.port
            except ValueError as e:
                raise ValueError(f"Invalid VM URL port in {vm_url!r}: {e}") from e
            resolved_url = raw_vm_url.rstrip("/")
        else:
            resolved_url = ""
        if vm_name is not None and not vm_name.strip():
            raise ValueError("vm_name cannot be empty or whitespace-only")
        if not resolved_url and vm_name:
            ip = discover_vm_ip(vm_name)
            if not ip:
                raise RuntimeError(
                    f"Could not resolve IP for VM {vm_name!r} via lume/tart. "
                    "Pass --vm-url with the guest host and port directly."
                )
            resolved_url = f"{http_scheme}://{ip}:{int(port)}"
        if not resolved_url:
            host = "127.0.0.1"
            resolved_url = f"{http_scheme}://{host}:{int(port)}"
        parsed = urlparse(resolved_url)
        scheme = (parsed.scheme or "").lower()
        target_host = (parsed.hostname or "").strip().lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"Unsupported VM URL scheme {scheme!r} (expected https or loopback http)")
        if scheme == "http" and not _is_loopback_host(target_host) and not allow_insecure_http:
            raise ValueError(
                f"Refusing plaintext HTTP connection to non-loopback VM host {target_host!r}. "
                "Use HTTPS, an SSH tunnel on 127.0.0.1, or pass --vm-allow-insecure-http / FASTCUA_VM_ALLOW_INSECURE_HTTP=1."
            )
        self.base_url = resolved_url
        self.allow_insecure_http = bool(allow_insecure_http)
        self.token = (token or "").strip() or None
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self.max_side = int(max_side)
        self.hold = click_hold_ms / 1000.0
        self.timeout_s = float(timeout_s)
        self.on_inject = on_inject or (lambda: None)
        self._closed = False
        self._auth_failed = False
        client_headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout_s, headers=client_headers)

    @property
    def input(self) -> "VMClientBackend":
        return self

    def is_alive(self) -> bool:
        return (not self._closed) and (not self._auth_failed)

    def health(self) -> dict:
        r = self._client.get("/health")
        r.raise_for_status()
        return r.json()

    def preview_jpeg(self) -> bytes:
        """Use the guest's thumbnail without decoding or touching the model frame."""
        if self._closed or self._auth_failed:
            raise RuntimeError("VM preview unavailable")
        r = self._client.get("/frame", params={"quality": 55, "max_side": 640}, timeout=1.0)
        if r.status_code in (401, 403):
            self._auth_failed = True
        r.raise_for_status()
        return r.content

    def capture(self) -> tuple[Frame, dict]:
        if self._closed:
            raise RuntimeError("VMClientBackend is closed")
        r = self._client.get(
            "/frame",
            params={"quality": self.jpeg_quality, "max_side": self.max_side},
        )
        if r.status_code in (401, 403):
            self._auth_failed = True
        r.raise_for_status()
        rgb = _decode_jpeg(r.content)
        ox = float(r.headers.get("X-Origin-X", "0"))
        oy = float(r.headers.get("X-Origin-Y", "0"))
        sx = float(r.headers.get("X-Scale-X", "1"))
        sy = float(r.headers.get("X-Scale-Y", str(sx)))
        frame = Frame(rgb, ox, oy, sx, time.monotonic(), sy)
        return frame, {
            "backend": "vm",
            "vm_url": self.base_url,
            "window_rect": frame.screen_rect,
        }

    def _post_act(self, payload: dict) -> None:
        if self._closed:
            raise RuntimeError("VMClientBackend is closed")
        body = dict(payload)
        if not body.get("action_id"):
            body["action_id"] = uuid.uuid4().hex
        try:
            r = self._client.post("/act", json=body)
            if r.status_code in (401, 403):
                self._auth_failed = True
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            # Raise RuntimeError for ANY post-send transport/decode/response error so callers never retry with a new action_id
            raise RuntimeError(f"VM action transport/response error (not retried): {e}") from e
        if not isinstance(data, dict) or not data.get("ok"):
            err_msg = data.get("error") if isinstance(data, dict) else f"invalid response payload: {type(data).__name__}"
            raise RuntimeError(f"VM action failed: {err_msg}")
        self.on_inject()

    def move(self, x: float, y: float) -> None:
        self._post_act({"op": "move", "x": float(x), "y": float(y)})

    def click(self, x: float, y: float, button: str = "left", count: int = 1) -> None:
        self._post_act({"op": "click", "x": float(x), "y": float(y), "button": button, "count": int(count)})

    def drag(self, x1: float, y1: float, x2: float, y2: float, duration_ms: float = 180.0, steps: int = 12) -> None:
        self._post_act({
            "op": "drag",
            "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
            "duration_ms": float(duration_ms), "steps": int(steps),
        })

    def scroll(self, x: float, y: float, dy: int = -5, dx: int = 0) -> None:
        self._post_act({"op": "scroll", "x": float(x), "y": float(y), "dy": int(dy), "dx": int(dx)})

    def hotkey(self, *keys: str) -> None:
        self._post_act({"op": "hotkey", "keys": list(keys)})

    def type_unicode(self, text: str, chunk: int = 4) -> None:
        self._post_act({"op": "type_unicode", "text": text, "chunk": int(chunk)})

    def type_text(self, text: str, paste_threshold: int = 24) -> str:
        self._post_act({"op": "type_text", "text": text, "paste_threshold": int(paste_threshold)})
        return "vm-type"

    def close(self) -> None:
        self._closed = True
        try:
            self._client.close()
        except Exception:
            pass

    def __enter__(self) -> "VMClientBackend":
        info = self.health()
        if isinstance(info, dict) and info.get("auth_required"):
            r = self._client.get("/auth")
            if r.status_code == 404:
                r = self._client.get("/frame", params={"quality": 30, "max_side": 64})
            if r.status_code in (401, 403):
                self._auth_failed = True
            r.raise_for_status()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
