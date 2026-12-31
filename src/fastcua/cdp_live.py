"""Non-intrusive background browser backend over Chrome DevTools Protocol (CDP).

Launches an isolated Chromium/Chrome/Edge/Arc/Brave window with a temporary profile and
anti-background-throttling flags, captures frames via `Page.captureScreenshot`, injects
input via `Input.dispatchMouseEvent` / `Input.dispatchKeyEvent` / `Input.insertText`
(zero OS mouse or focus interference), and renders an in-page virtual second cursor.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import ax
from .cdp import _DOM_EXTRACT_JS, CDPClient, _js_click, _js_type, discover_tabs
from .geometry import Frame, Rect

_MAC_CHROMIUM_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Arc.app/Contents/MacOS/Arc",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)

# Map fastcua key names -> (DOM key, DOM code, Windows virtual keyCode)
_CDP_KEY_MAP: dict[str, tuple[str, str, int]] = {
    "return": ("Enter", "Enter", 13),
    "enter": ("Enter", "Enter", 13),
    "tab": ("Tab", "Tab", 9),
    "space": (" ", "Space", 32),
    "backspace": ("Backspace", "Backspace", 8),
    "delete": ("Backspace", "Backspace", 8),
    "del": ("Delete", "Delete", 46),
    "forwarddelete": ("Delete", "Delete", 46),
    "escape": ("Escape", "Escape", 27),
    "esc": ("Escape", "Escape", 27),
    "left": ("ArrowLeft", "ArrowLeft", 37),
    "up": ("ArrowUp", "ArrowUp", 38),
    "right": ("ArrowRight", "ArrowRight", 39),
    "down": ("ArrowDown", "ArrowDown", 40),
    "home": ("Home", "Home", 36),
    "end": ("End", "End", 35),
    "pageup": ("PageUp", "PageUp", 33),
    "pagedown": ("PageDown", "PageDown", 34),
}

_CDP_MOD_BITS: dict[str, int] = {
    "alt": 1, "opt": 1, "option": 1,
    "ctrl": 2, "control": 2,
    "cmd": 4, "command": 4, "meta": 4,
    "shift": 8,
}

_CURSOR_OVERLAY_JS = r"""
(() => {
  if (window.__fastcua_cursor_installed) return;
  window.__fastcua_cursor_installed = true;
  const ensure = () => {
    if (!document.documentElement) return null;
    let el = document.getElementById('__fastcua_cursor__');
    if (!el) {
      el = document.createElement('div');
      el.id = '__fastcua_cursor__';
      el.style.cssText = [
        'position:fixed', 'left:-100px', 'top:-100px', 'width:24px', 'height:24px',
        'pointer-events:none', 'z-index:2147483647',
        'transform:translate(-2px,-2px)',
        'transition:left 40ms linear, top 40ms linear',
        'filter:drop-shadow(0 1px 3px rgba(0,0,0,0.45))',
      ].join(';');
      el.innerHTML = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        + '<path d="M3 2L19 12L12 13.5L9.5 21L3 2Z" fill="#00E5FF" stroke="#0B132B" stroke-width="1.6" stroke-linejoin="round"/>'
        + '</svg>';
      document.documentElement.appendChild(el);
    }
    return el;
  };
  window.__fastcua_set_cursor_visible = (v) => {
    const el = ensure();
    if (el) el.style.display = v ? 'block' : 'none';
  };
  window.__fastcua_move_cursor = (x, y, clicked) => {
    const el = ensure();
    if (!el) return;
    el.style.display = 'block';
    el.style.left = x + 'px';
    el.style.top = y + 'px';
    if (clicked && document.documentElement) {
      const r = document.createElement('div');
      r.style.cssText = [
        'position:fixed', 'left:' + (x - 12) + 'px', 'top:' + (y - 12) + 'px',
        'width:24px', 'height:24px', 'border-radius:50%',
        'border:2.5px solid #00E5FF', 'background:rgba(0,229,255,0.22)',
        'pointer-events:none', 'z-index:2147483646',
        'transition:transform 260ms ease-out, opacity 260ms ease-out',
        'transform:scale(0.5)', 'opacity:1',
      ].join(';');
      document.documentElement.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(2.1)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 280);
    }
  };
})();
"""


def _frontmost_app_pid() -> int | None:
    try:
        from AppKit import NSWorkspace
        fa = NSWorkspace.sharedWorkspace().frontmostApplication()
        return int(fa.processIdentifier()) if fa is not None else None
    except Exception:
        return None


def _set_pid_hidden(pid: int, hidden: bool) -> bool:
    ok = False
    try:
        import ApplicationServices as AS
        app_el = AS.AXUIElementCreateApplication(int(pid))
        err = AS.AXUIElementSetAttributeValue(app_el, "AXHidden", bool(hidden))
        if err == 0:
            ok = True
    except Exception:
        pass
    if not ok:
        try:
            from AppKit import NSRunningApplication
            ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
            if ra is not None:
                ok = bool(ra.hide() if hidden else ra.unhide())
        except Exception:
            pass
    return ok


def _activate_pid(pid: int) -> bool:
    try:
        from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication
        ra = NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
        if ra is None:
            return False
        ra.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
        if ax.is_trusted():
            try:
                import ApplicationServices as AS
                app_el = ax.app_element(int(pid))
                win = ax._attr(app_el, "AXFocusedWindow")
                if win is None:
                    wins_ax = ax._attr(app_el, "AXWindows")
                    win = wins_ax[0] if ax._is_seq(wins_ax) and len(wins_ax) > 0 else None
                if win is not None:
                    AS.AXUIElementPerformAction(win, "AXRaise")
            except Exception:
                pass
        return True
    except Exception:
        return False


_DOM_AX_JS = r"""((limit) => {
  const maxTotal = Math.max(20, Number(limit) || 120);
  const maxHeadings = 25;
  const interactiveSel = [
    'a[href]', 'button', 'input:not([type="hidden"])', 'textarea', 'select',
    '[role="button"]', '[role="link"]', '[role="tab"]', '[role="textbox"]',
    '[role="searchbox"]', '[role="combobox"]', '[role="menuitem"]',
    '[role="checkbox"]', '[role="radio"]', '[contenteditable="true"]',
  ].join(', ');
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;

  const isVisible = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) return null;
    if (r.bottom < 0 || r.top > vh + 40 || r.right < 0 || r.left > vw + 40) return null;
    if (el.getAttribute('aria-hidden') === 'true') return null;
    const st = window.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.05) {
      return null;
    }
    return r;
  };

  const mapRole = (el) => {
    const tag = el.tagName.toLowerCase();
    const roleAttr = (el.getAttribute('role') || '').toLowerCase();
    const typ = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input') {
      if (typ === 'search' || roleAttr === 'searchbox') return 'AXSearchField';
      if (typ === 'checkbox') return 'AXCheckBox';
      if (typ === 'radio') return 'AXRadioButton';
      if (typ === 'submit' || typ === 'button' || typ === 'reset' || typ === 'image') return 'AXButton';
      return 'AXTextField';
    }
    if (tag === 'textarea') return 'AXTextArea';
    if (tag === 'select') return 'AXPopUpButton';
    if (el.isContentEditable || roleAttr === 'textbox') return 'AXTextField';
    if (roleAttr === 'searchbox') return 'AXSearchField';
    if (roleAttr === 'combobox') return 'AXComboBox';
    if (roleAttr === 'button' || tag === 'button') return 'AXButton';
    if (roleAttr === 'link' || tag === 'a') return 'AXLink';
    if (roleAttr === 'tab') return 'AXTab';
    if (roleAttr === 'menuitem') return 'AXMenuItem';
    if (roleAttr === 'checkbox') return 'AXCheckBox';
    if (roleAttr === 'radio') return 'AXRadioButton';
    if (tag === 'h1' || tag === 'h2' || tag === 'h3') return 'AXStaticText';
    return 'AXGroup';
  };

  const clean = (s) => (s || '').replace(/\s+/g, ' ').trim().slice(0, 160);
  const out = [];
  const seenRects = new Set();

  const pushEl = (el, forcedRole) => {
    const r = isVisible(el);
    if (!r) return false;
    const role = forcedRole || mapRole(el);
    const tag = el.tagName.toLowerCase();
    const typ = (el.getAttribute('type') || '').toLowerCase();
    const ariaLabel = clean(el.getAttribute('aria-label'));
    const attrTitle = clean(el.getAttribute('title'));
    const placeholder = clean(el.getAttribute('placeholder'));
    const ident = clean(el.id || el.getAttribute('name'));
    const isInputLike = tag === 'input' || tag === 'textarea' || tag === 'select' || el.isContentEditable;
    let title = '';
    if (tag === 'input' && (typ === 'submit' || typ === 'button' || typ === 'reset')) {
      title = clean(el.value) || ariaLabel || attrTitle;
    } else if (isInputLike) {
      const lbl = (el.labels && el.labels[0] && el.labels[0].innerText) ? clean(el.labels[0].innerText) : '';
      title = ariaLabel || lbl || attrTitle;
    } else {
      title = clean(el.innerText) || ariaLabel || attrTitle;
    }
    const desc = ariaLabel || attrTitle;
    let val = '';
    if (typ !== 'password') {
      if (typeof el.value === 'string') val = clean(el.value);
      else if (el.isContentEditable) val = clean(el.innerText);
    }
    const rk = `${role}:${Math.round(r.left)},${Math.round(r.top)},${Math.round(r.width)},${Math.round(r.height)}:${title}`;
    if (seenRects.has(rk)) return false;
    seenRects.add(rk);
    out.push({
      role,
      title,
      desc,
      placeholder,
      value: val,
      ident,
      enabled: !(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      rect: [
        Math.round(r.left * 10) / 10,
        Math.round(r.top * 10) / 10,
        Math.round(r.width * 10) / 10,
        Math.round(r.height * 10) / 10,
      ],
    });
    return true;
  };

  const interactiveCap = Math.max(10, maxTotal - maxHeadings);
  for (const el of document.querySelectorAll(interactiveSel)) {
    if (out.length >= interactiveCap) break;
    pushEl(el, null);
  }
  let hCount = 0;
  for (const el of document.querySelectorAll('h1, h2, h3')) {
    if (out.length >= maxTotal || hCount >= maxHeadings) break;
    if (pushEl(el, 'AXStaticText')) hCount += 1;
  }
  return out;
})"""


def find_chromium_binary() -> str | None:
    env_bin = os.environ.get("FASTCUA_CHROME_PATH", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    for p in _MAC_CHROMIUM_PATHS:
        if Path(p).exists():
            return p
    for name in ("google-chrome", "chromium", "chromium-browser", "brave-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes to RGB uint8 ndarray matching Frame.image convention."""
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


def _key_spec(k: str) -> tuple[str, str, int, str]:
    """Return (dom_key, dom_code, vk_code, text)."""
    kl = k.lower().strip()
    if kl in _CDP_KEY_MAP:
        dk, dc, vk = _CDP_KEY_MAP[kl]
        txt = "\r" if dk == "Enter" else (" " if dk == " " else "")
        return dk, dc, vk, txt
    if len(kl) == 1 and "a" <= kl <= "z":
        return kl, f"Key{kl.upper()}", ord(kl.upper()), kl
    if len(kl) == 1 and "0" <= kl <= "9":
        return kl, f"Digit{kl}", ord(kl), kl
    if kl.startswith("f") and kl[1:].isdigit():
        n = int(kl[1:])
        return f"F{n}", f"F{n}", 111 + n, ""
    if len(k) == 1:
        return k, "", ord(k.upper()), k
    return k, k, 0, ""


class _PersistentCDP:
    """Thread-safe persistent CDP WebSocket client wrapping `CDPClient`."""

    def __init__(self, ws_url: str, timeout_s: float = 8.0) -> None:
        self.ws_url = ws_url
        self._client = CDPClient(ws_url, timeout_s=timeout_s)
        self._lock = threading.Lock()

    def call(self, method: str, params: dict | None = None) -> dict:
        with self._lock:
            return self._client.call(method, params)

    def close(self) -> None:
        with self._lock:
            self._client.close()


class CDPInput:
    """Input-compatible dispatcher that sends mouse/keyboard events over CDP with zero OS interference."""

    def __init__(
        self,
        cdp: _PersistentCDP,
        *,
        click_hold_ms: float = 12.0,
        show_cursor: bool = True,
        on_inject=None,
    ) -> None:
        self._cdp = cdp
        self.hold = click_hold_ms / 1000.0
        self.show_cursor = show_cursor
        self.on_inject = on_inject or (lambda: None)

    def _call_mut(self, method: str, params: dict | None = None) -> dict:
        try:
            return self._cdp.call(method, params)
        except Exception as e:
            raise RuntimeError(
                f"CDP write {method} failed with uncertain outcome (not retried): {e}"
            ) from e

    def _update_cursor(self, x: float, y: float, clicked: bool = False) -> None:
        if not self.show_cursor:
            return
        try:
            self._cdp.call(
                "Runtime.evaluate",
                {
                    "expression": f"window.__fastcua_move_cursor && window.__fastcua_move_cursor({x:.1f}, {y:.1f}, {'true' if clicked else 'false'})",
                    "returnByValue": False,
                },
            )
        except Exception:
            pass

    def move(self, x: float, y: float) -> None:
        self._call_mut("Input.dispatchMouseEvent", {
            "type": "mouseMoved",
            "x": float(x),
            "y": float(y),
            "button": "none",
            "buttons": 0,
        })
        self._update_cursor(x, y, clicked=False)
        self.on_inject()

    def click(self, x: float, y: float, button: str = "left", count: int = 1) -> None:
        btn = "right" if button == "right" else "left"
        buttons_mask = 2 if btn == "right" else 1
        self.move(x, y)
        for i in range(1, count + 1):
            self._call_mut("Input.dispatchMouseEvent", {
                "type": "mousePressed",
                "x": float(x),
                "y": float(y),
                "button": btn,
                "buttons": buttons_mask,
                "clickCount": i,
            })
            if self.hold > 0:
                time.sleep(self.hold)
            self._call_mut("Input.dispatchMouseEvent", {
                "type": "mouseReleased",
                "x": float(x),
                "y": float(y),
                "button": btn,
                "buttons": 0,
                "clickCount": i,
            })
            if i < count and self.hold > 0:
                time.sleep(self.hold)
        self._update_cursor(x, y, clicked=True)
        self.on_inject()

    def drag(self, x1: float, y1: float, x2: float, y2: float, duration_ms: float = 180.0, steps: int = 12) -> None:
        n = max(2, int(steps))
        step_sleep = max(0.002, (float(duration_ms) / 1000.0) / n)
        self.move(x1, y1)
        self._call_mut("Input.dispatchMouseEvent", {
            "type": "mousePressed",
            "x": float(x1),
            "y": float(y1),
            "button": "left",
            "buttons": 1,
            "clickCount": 1,
        })
        for i in range(1, n + 1):
            t = i / n
            xi = x1 + (x2 - x1) * t
            yi = y1 + (y2 - y1) * t
            self._call_mut("Input.dispatchMouseEvent", {
                "type": "mouseMoved",
                "x": float(xi),
                "y": float(yi),
                "button": "left",
                "buttons": 1,
            })
            time.sleep(step_sleep)
        self._call_mut("Input.dispatchMouseEvent", {
            "type": "mouseReleased",
            "x": float(x2),
            "y": float(y2),
            "button": "left",
            "buttons": 0,
            "clickCount": 1,
        })
        self._update_cursor(x2, y2, clicked=True)
        self.on_inject()

    def scroll(self, x: float, y: float, dy: int = -5, dx: int = 0) -> None:
        # fastcua convention: dy < 0 scrolls content down -> positive deltaY in wheel event
        delta_y = float(-int(dy) * 48)
        delta_x = float(-int(dx) * 48)
        self._call_mut("Input.dispatchMouseEvent", {
            "type": "mouseWheel",
            "x": float(x),
            "y": float(y),
            "deltaX": delta_x,
            "deltaY": delta_y,
        })
        self._update_cursor(x, y, clicked=False)
        self.on_inject()

    def hotkey(self, *keys: str) -> None:
        cleaned = [k.lower().strip() for k in keys if k and k.strip()]
        if not cleaned:
            raise ValueError("hotkey requires at least one key")
        modifiers = 0
        main_keys: list[str] = []
        for k in cleaned:
            if k in _CDP_MOD_BITS:
                modifiers |= _CDP_MOD_BITS[k]
            else:
                main_keys.append(k)
        if not main_keys:
            return
        edit_cmds = {
            "a": "selectAll",
            "c": "copy",
            "x": "cut",
            "v": "paste",
            "z": "undo",
            "y": "redo",
        }
        has_primary_mod = bool(modifiers & (2 | 4))
        has_alt = bool(modifiers & 1)
        has_shift = bool(modifiers & 8)
        for k in main_keys:
            dk, dc, vk, txt = _key_spec(k)
            commands: list[str] = []
            if has_primary_mod and not has_alt:
                if k == "z" and has_shift:
                    commands = ["redo"]
                elif not has_shift and k in edit_cmds:
                    commands = [edit_cmds[k]]
            params: dict = {
                "type": "rawKeyDown" if (modifiers and (txt or commands)) else "keyDown",
                "key": dk,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
                "modifiers": modifiers,
            }
            if dc:
                params["code"] = dc
            if commands:
                params["commands"] = commands
            if txt and not (modifiers & (2 | 4)):  # don't emit text for Ctrl/Cmd shortcuts
                params["text"] = txt
                params["unmodifiedText"] = txt
            self._call_mut("Input.dispatchKeyEvent", params)
            up_params = {
                "type": "keyUp",
                "key": dk,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
                "modifiers": modifiers,
            }
            if dc:
                up_params["code"] = dc
            self._call_mut("Input.dispatchKeyEvent", up_params)
        self.on_inject()

    def type_unicode(self, text: str, chunk: int = 4) -> None:
        if not text:
            return
        self._call_mut("Input.insertText", {"text": text})
        self.on_inject()

    def type_text(self, text: str, paste_threshold: int = 24) -> str:
        if not text:
            return "cdp-empty"
        parts = text.split("\n")
        for idx, part in enumerate(parts):
            if part:
                self._call_mut("Input.insertText", {"text": part})
            if idx < len(parts) - 1:
                self.hotkey("return")
        self.on_inject()
        return "cdp-insert"


def normalize_page_url(url: str) -> str:
    """Canonicalize an HTTP(S) page URL for same-page tab deduplication."""
    raw = (url or "").strip()
    if not raw:
        return ""
    sp = urlsplit(raw)
    scheme = (sp.scheme or "").lower()
    if scheme not in ("http", "https"):
        return raw.rstrip("/").lower()
    host = (sp.hostname or "").lower()
    if not host:
        return raw.rstrip("/").lower()
    port = sp.port  # Let invalid ports raise ValueError instead of silently dropping them
    if port is not None and ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        port = None
    host_str = f"[{host}]" if ":" in host else host
    netloc = f"{host_str}:{port}" if port is not None else host_str
    path = sp.path or "/"
    frag = (sp.fragment or "").strip()
    out = f"{scheme}://{netloc}{path}"
    if sp.query:
        out += f"?{sp.query}"
    if frag:
        out += f"#{frag}"
    return out


def managed_browser_state_path(home: Path) -> Path:
    return Path(home) / "managed_browser.json"


@contextmanager
def _managed_browser_lock(home: Path):
    lock_path = Path(home) / "managed_browser.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            fh.close()
        except Exception:
            pass


def managed_chrome_profile_dir(home: Path) -> Path:
    # Never reopen the keychain-backed profile with a different credential store.
    return Path(home) / ("chrome-profile-mock" if sys.platform == "darwin" else "chrome-profile")


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _cdp_port_alive(port: int | None, timeout_s: float = 0.6) -> bool:
    if not port or int(port) <= 0:
        return False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/json/version", timeout=timeout_s) as resp:
            return int(getattr(resp, "status", 200) or 200) == 200
    except Exception:
        try:
            found, _ = discover_tabs(port=int(port), timeout_s=timeout_s)
            return found is not None
        except Exception:
            return False


def _read_managed_browser_state(home: Path) -> dict | None:
    p = managed_browser_state_path(home)
    try:
        if not p.exists():
            return None
        data = json.loads(p.read_text("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_managed_browser_state(home: Path, state: dict) -> None:
    p = managed_browser_state_path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), "utf-8")
    os.replace(tmp, p)


def _clear_managed_browser_state(home: Path, *, only_pid: int | None = None) -> None:
    p = managed_browser_state_path(home)
    if only_pid is not None:
        cur = _read_managed_browser_state(home)
        if cur is not None and int(cur.get("pid") or 0) not in (0, int(only_pid)):
            return
    try:
        p.unlink(missing_ok=True)
    except Exception:
        pass


def _terminate_pid_gracefully(pid: int, timeout_s: float = 2.5) -> None:
    if not _pid_is_alive(pid):
        return
    try:
        os.kill(int(pid), signal.SIGTERM)
    except Exception:
        return
    deadline = time.monotonic() + max(0.2, float(timeout_s))
    while time.monotonic() < deadline:
        if not _pid_is_alive(pid):
            return
        time.sleep(0.08)
    try:
        os.kill(int(pid), signal.SIGKILL)
    except Exception:
        pass


def _cleanup_stale_chrome_locks(profile_dir: Path) -> None:
    for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
        lp = profile_dir / name
        try:
            if lp.is_symlink() or lp.exists():
                lp.unlink()
        except Exception:
            pass


class CDPLiveSession:
    """Manages an isolated background Chromium instance (or existing CDP port) for realtime Computer Use."""

    def __init__(
        self,
        *,
        url: str = "about:blank",
        port: int | None = None,
        target_id: str | None = None,
        headless: bool = False,
        hide_window: bool = False,
        width: int = 1280,
        height: int = 800,
        jpeg_quality: int = 75,
        show_cursor: bool = True,
        click_hold_ms: float = 8.0,
        cdp_client: _PersistentCDP | None = None,
        reuse_managed_browser: bool = False,
        managed_home: Path | None = None,
        force_reload: bool = False,
    ) -> None:
        self.url = url or "about:blank"
        self.port = port
        self.target_id = (target_id or "").strip() or None
        self.headless = headless
        self.hide_window = bool(hide_window)
        self.width = int(width)
        self.height = int(height)
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self.show_cursor = show_cursor
        self.click_hold_ms = click_hold_ms
        self.reuse_managed_browser = bool(reuse_managed_browser)
        self.managed_home = Path(managed_home) if managed_home is not None else (Path.home() / ".fastcua")
        self.force_reload = bool(force_reload)
        self._proc: subprocess.Popen | None = None
        self._tmp_dir: str | None = None
        self._cdp: _PersistentCDP | None = cdp_client
        self._input: CDPInput | None = None
        self._owns_browser = False
        self._reused_managed_browser = False
        self._managed_singleton = False
        self._created_target_id: str | None = None
        self._browser_pid: int | None = None
        self._prev_front_pid: int | None = None
        self._active_ws_url: str | None = getattr(cdp_client, "ws_url", None) if cdp_client is not None else None
        self._active_target_id: str | None = self.target_id
        self._cursor_hidden_for_user: bool = False
        self._last_tab_sync_ts: float = 0.0
        self._target_lock = threading.RLock()

    @property
    def input(self) -> CDPInput:
        if self._input is None:
            raise RuntimeError("CDPLiveSession not started; call start() or use `with CDPLiveSession(...)`")
        return self._input

    @staticmethod
    def _pick_active_tab(tabs: list[dict], target_id: str | None = None) -> dict | None:
        for tab in tabs or ():
            tid = str(tab.get("id") or "")
            if target_id is not None and tid != target_id:
                continue
            url_s = str(tab.get("url") or "").strip().lower()
            if target_id is None and url_s.startswith(("devtools://", "chrome-extension://")):
                continue
            ws = tab.get("webSocketDebuggerUrl") or tab.get("ws")
            if ws:
                return tab
        return None

    @classmethod
    def _extract_ws_url(cls, tabs: list[dict], target_id: str | None = None) -> str | None:
        tab = cls._pick_active_tab(tabs, target_id=target_id)
        if tab is None:
            return None
        ws = tab.get("webSocketDebuggerUrl") or tab.get("ws")
        return str(ws) if ws else None

    @staticmethod
    def _find_tab_by_url(tabs: list[dict], url: str) -> dict | None:
        target_norm = normalize_page_url(url)
        if not target_norm:
            return None
        for tab in tabs or ():
            url_s = str(tab.get("url") or "").strip()
            if url_s.lower().startswith(("devtools://", "chrome-extension://")):
                continue
            ws = tab.get("webSocketDebuggerUrl") or tab.get("ws")
            if not ws:
                continue
            if normalize_page_url(url_s) == target_norm:
                return tab
        return None

    @staticmethod
    def _find_blank_tab(tabs: list[dict]) -> dict | None:
        for tab in tabs or ():
            ws = tab.get("webSocketDebuggerUrl") or tab.get("ws")
            if not ws:
                continue
            url_s = str(tab.get("url") or "").strip().lower()
            if url_s in ("", "about:blank") or url_s.startswith(("chrome://newtab", "chrome://new-tab-page")):
                return tab
        return None

    def _activate_tab(self, tab_id: str | None, timeout_s: float = 1.0) -> bool:
        if not tab_id or not self.port:
            return False
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{int(self.port)}/json/activate/{tab_id}",
                timeout=timeout_s,
            ) as resp:
                resp.read()
            return True
        except Exception:
            return False

    @staticmethod
    def _create_dedicated_tab(port: int, timeout_s: float = 2.0) -> tuple[str | None, str | None]:
        """Open a dedicated blank tab on an existing CDP port so user tabs remain untouched."""
        scheme = "http"
        endpoint = f"{scheme}://127.0.0.1:{int(port)}/json/new?about:blank"
        for method in ("PUT", "GET"):
            try:
                req = urllib.request.Request(endpoint, method=method)
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read().decode("utf-8", "replace")
                data = json.loads(raw)
                if isinstance(data, dict):
                    ws = data.get("webSocketDebuggerUrl") or data.get("ws")
                    tid = data.get("id")
                    if ws:
                        return str(ws), (str(tid) if tid else None)
            except Exception:
                continue
        return None, None

    def _wait_ws_url(self, port: int, timeout_s: float = 10.0) -> str:
        deadline = time.monotonic() + timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            if self.hide_window and not self.headless and self._browser_pid:
                _set_pid_hidden(self._browser_pid, True)
            try:
                _, tabs = discover_tabs(port=port, timeout_s=0.6)
                tab = self._pick_active_tab(tabs)
                if tab and tab.get("id"):
                    self._active_target_id = str(tab["id"])
                    return str(tab.get("webSocketDebuggerUrl") or tab["ws"])
            except Exception as e:
                last_err = str(e)
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"Browser exited prematurely with code {self._proc.returncode}")
            time.sleep(0.1)
        raise RuntimeError(f"Timed out waiting for CDP on port {port} ({last_err})")

    def start(self) -> "CDPLiveSession":
        already_at_target = False
        reused_needs_front_check = False
        reused_activated = False
        reused_tid: str | None = None
        if self._cdp is None:
            ws_url = None
            if self.target_id is not None:
                if self.port is None:
                    raise ValueError("target_id requires an existing CDP port")
                _, tabs = discover_tabs(port=self.port, timeout_s=0.6)
                ws_url = self._extract_ws_url(tabs or [], target_id=self.target_id)
                if ws_url is None:
                    raise RuntimeError(
                        f"Target tab {self.target_id!r} not found on CDP port {self.port}; "
                        "refusing to launch a new browser."
                    )
            elif self.port is not None:
                _, tabs = discover_tabs(port=self.port, timeout_s=0.6)
                if tabs:
                    new_ws, new_tid = self._create_dedicated_tab(self.port)
                    if not new_ws:
                        raise RuntimeError(
                            f"Failed to create a dedicated tab on existing CDP port {self.port}; "
                            "refusing to hijack an existing browser tab (pass target_id explicitly to reuse one)."
                        )
                    ws_url = new_ws
                    self._created_target_id = new_tid
            if ws_url is None:
                def _launch_or_reuse_managed() -> tuple[str, bool, bool, bool, str | None]:
                    nonlocal already_at_target
                    use_shared_profile = self.reuse_managed_browser and self.port is None and self.target_id is None
                    if use_shared_profile:
                        rec = _read_managed_browser_state(self.managed_home)
                        if rec is not None:
                            rec_pid = int(rec.get("pid") or 0) or None
                            rec_port = int(rec.get("port") or 0) or None
                            rec_headless = bool(rec.get("headless", False))
                            pid_live = bool(rec_pid and _pid_is_alive(rec_pid))
                            port_live = bool(rec_port and pid_live and _cdp_port_alive(rec_port))
                            if pid_live and rec_port and not port_live:
                                # Wait briefly in case a concurrent process just launched Chrome
                                wait_dl = time.monotonic() + 2.0
                                while time.monotonic() < wait_dl and _pid_is_alive(rec_pid):
                                    if _cdp_port_alive(rec_port, timeout_s=0.3):
                                        port_live = True
                                        break
                                    time.sleep(0.1)
                            if pid_live and port_live and rec_port:
                                if rec_headless == self.headless:
                                    self.port = rec_port
                                    self._browser_pid = rec_pid
                                    self._owns_browser = True
                                    self._managed_singleton = True
                                    self._reused_managed_browser = True
                                    _, tabs = discover_tabs(port=rec_port, timeout_s=0.6)
                                    front_tab = self._pick_active_tab(tabs)
                                    front_tid = str((front_tab or {}).get("id") or "") or None
                                    chosen = None
                                    if self.url and self.url != "about:blank":
                                        chosen = self._find_tab_by_url(tabs, self.url)
                                        if chosen is not None:
                                            already_at_target = True
                                    if chosen is None:
                                        chosen = self._find_blank_tab(tabs)
                                    r_tid: str | None = None
                                    r_act = False
                                    r_need_front = False
                                    found_ws: str | None = None
                                    if chosen is not None:
                                        r_tid = str(chosen.get("id") or "") or None
                                        r_need_front = bool(r_tid and r_tid != front_tid)
                                        if r_tid and r_need_front:
                                            r_act = self._activate_tab(r_tid)
                                        elif r_tid:
                                            r_act = True
                                        found_ws = str(chosen.get("webSocketDebuggerUrl") or chosen.get("ws") or "") or None
                                        self._active_target_id = r_tid
                                    if found_ws is None:
                                        new_ws, new_tid = self._create_dedicated_tab(rec_port)
                                        if not new_ws:
                                            raise RuntimeError(
                                                f"Failed to create a dedicated tab on managed CDP port {rec_port}; "
                                                "refusing to overwrite an existing tab"
                                            )
                                        found_ws = new_ws
                                        self._created_target_id = new_tid
                                        self._active_target_id = new_tid
                                    if self.hide_window and not self.headless and self._browser_pid:
                                        _set_pid_hidden(self._browser_pid, True)
                                    return found_ws, already_at_target, r_need_front, r_act, r_tid
                                else:
                                    # Other sessions may still own pages in the shared profile.
                                    use_shared_profile = False
                            elif not pid_live:
                                _clear_managed_browser_state(self.managed_home, only_pid=rec_pid)
                            else:
                                # Live PID owns the shared profile without a healthy CDP port: do not touch its locks
                                use_shared_profile = False

                    chrome = find_chromium_binary()
                    if not chrome:
                        raise RuntimeError(
                            "No Chromium/Chrome/Edge/Arc/Brave binary found. "
                            "Install Chrome or set FASTCUA_CHROME_PATH."
                        )
                    port = self.port or pick_free_port()
                    self.port = port
                    if use_shared_profile:
                        profile_dir = managed_chrome_profile_dir(self.managed_home)
                        profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                        _cleanup_stale_chrome_locks(profile_dir)
                        user_data_dir = str(profile_dir)
                        self._tmp_dir = None
                    else:
                        self._tmp_dir = tempfile.mkdtemp(prefix="fastcua-cdp-")
                        user_data_dir = self._tmp_dir
                    cmd = [
                        chrome,
                        f"--remote-debugging-port={port}",
                        f"--user-data-dir={user_data_dir}",
                        f"--window-size={self.width},{self.height}",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--disable-background-timer-throttling",
                        "--disable-renderer-backgrounding",
                        "--disable-backgrounding-occluded-windows",
                        "--disable-ipc-flooding-protection",
                        "--disable-features=CalculateNativeWinOcclusion",
                    ]
                    # Only our isolated launches reach this block. Attaching to an
                    # existing Chrome must not alter its profile or Keychain policy.
                    if sys.platform == "darwin":
                        cmd.append("--use-mock-keychain")
                    if self.headless:
                        cmd.append("--headless=new")
                    cmd.append("about:blank")
                    prev_front = _frontmost_app_pid() if (self.hide_window and not self.headless) else None
                    self._proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    self._owns_browser = True
                    raw_pid = getattr(self._proc, "pid", None)
                    self._browser_pid = int(raw_pid) if raw_pid is not None else None
                    if use_shared_profile and self._browser_pid:
                        self._managed_singleton = True
                        _write_managed_browser_state(
                            self.managed_home,
                            {
                                "pid": self._browser_pid,
                                "port": port,
                                "headless": self.headless,
                                "user_data_dir": user_data_dir,
                            },
                        )
                    if self.hide_window and not self.headless and self._browser_pid:
                        _set_pid_hidden(self._browser_pid, True)
                    launched_ws = self._wait_ws_url(port)
                    if self.hide_window and not self.headless and self._browser_pid:
                        for _ in range(6):
                            if _set_pid_hidden(self._browser_pid, True):
                                break
                            time.sleep(0.05)
                        if prev_front and prev_front != self._browser_pid and _frontmost_app_pid() == self._browser_pid:
                            _activate_pid(prev_front)
                    return launched_ws, False, False, False, None

                if self.reuse_managed_browser and self.port is None and self.target_id is None:
                    with _managed_browser_lock(self.managed_home):
                        ws_url, already_at_target, reused_needs_front_check, reused_activated, reused_tid = _launch_or_reuse_managed()
                else:
                    ws_url, already_at_target, reused_needs_front_check, reused_activated, reused_tid = _launch_or_reuse_managed()
            self._cdp = _PersistentCDP(ws_url, timeout_s=10.0)
            self._active_ws_url = ws_url
            if self._active_target_id is None and self._created_target_id:
                self._active_target_id = self._created_target_id
        elif self._active_ws_url is None:
            self._active_ws_url = getattr(self._cdp, "ws_url", None)

        try:
            self._cdp.call("Page.enable")
            self._cdp.call("Runtime.enable")
            if reused_needs_front_check and reused_tid:
                brought = False
                try:
                    self._cdp.call("Page.bringToFront")
                    brought = True
                except Exception:
                    brought = False
                if not reused_activated and not brought:
                    _, fresh_tabs = discover_tabs(port=self.port, timeout_s=0.6)
                    fresh_front = self._pick_active_tab(fresh_tabs)
                    fresh_tid = str((fresh_front or {}).get("id") or "") or None
                    if fresh_tid != reused_tid:
                        raise RuntimeError(f"Failed to activate reused tab {reused_tid!r} for {self.url!r}")
            self._install_cursor_overlay()
            if self.url and self.url != "about:blank" and (self.force_reload or not already_at_target):
                if self.force_reload:
                    self.navigate(self.url, force_reload=True)
                else:
                    self.navigate(self.url)
        except Exception:
            self.close()
            raise

        self._input = CDPInput(
            self._cdp,
            click_hold_ms=self.click_hold_ms,
            show_cursor=self.show_cursor,
        )
        return self

    def _install_cursor_overlay(self, cdp_client: _PersistentCDP | None = None) -> None:
        client = cdp_client or self._cdp
        if client is None or not self.show_cursor:
            return
        try:
            client.call("Page.addScriptToEvaluateOnNewDocument", {"source": _CURSOR_OVERLAY_JS})
            client.call("Runtime.evaluate", {"expression": _CURSOR_OVERLAY_JS})
            if self._cursor_hidden_for_user:
                client.call(
                    "Runtime.evaluate",
                    {
                        "expression": "window.__fastcua_set_cursor_visible && window.__fastcua_set_cursor_visible(false)",
                        "returnByValue": False,
                    },
                )
        except Exception:
            pass

    @staticmethod
    def _is_reconnectable_cdp_error(exc: Exception) -> bool:
        if isinstance(exc, (BrokenPipeError, ConnectionError, TimeoutError, json.JSONDecodeError)):
            return True
        if isinstance(exc, OSError) and not isinstance(exc, (FileNotFoundError, PermissionError)):
            return True
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "target closed",
                "session closed",
                "session with given id",
                "detached",
                "not attached",
                "cannot find context",
                "execution context was destroyed",
                "inspected target navigated",
                "websocket",
                "closed unexpectedly",
                "closed by peer",
                "broken pipe",
                "unable to capture screenshot",
            )
        )

    def _connect_tab_locked(self, tab: dict, *, force_reconnect: bool = False) -> bool:
        new_ws = str(tab.get("webSocketDebuggerUrl") or tab.get("ws") or "")
        new_tid = str(tab.get("id") or "") or None
        if not new_ws:
            return False

        if not force_reconnect and self._cdp is not None and new_ws == self._active_ws_url:
            if tab.get("url"):
                self.url = str(tab["url"])
            if new_tid:
                self._active_target_id = new_tid
            return False

        old_cdp = self._cdp
        new_cdp: _PersistentCDP | None = None
        try:
            new_cdp = _PersistentCDP(new_ws, timeout_s=10.0)
            new_cdp.call("Page.enable")
            new_cdp.call("Runtime.enable")
        except Exception:
            if new_cdp is not None:
                try:
                    new_cdp.close()
                except Exception:
                    pass
            return False

        self._cdp = new_cdp
        self._active_ws_url = new_ws
        if new_tid is not None:
            self._active_target_id = new_tid
        if self._input is not None:
            self._input._cdp = new_cdp
        if tab.get("url"):
            self.url = str(tab["url"])
        self._install_cursor_overlay(new_cdp)
        if old_cdp is not None and old_cdp is not new_cdp:
            try:
                old_cdp.close()
            except Exception:
                pass
        return True

    _MUTATING_CDP_METHODS = frozenset({
        "Input.dispatchMouseEvent",
        "Input.dispatchKeyEvent",
        "Input.insertText",
        "Page.navigate",
        "Page.reload",
    })

    def sync_active_target(
        self,
        *,
        force_reconnect: bool = False,
        min_interval_s: float = 0.0,
        allow_tab_switch: bool = False,
    ) -> bool:
        """Follow the active tab on owned Chrome instances or reconnect after target/socket disconnects."""
        with self._target_lock:
            if not self.port:
                return False
            if self._owns_browser:
                if self._proc is not None and self._proc.poll() is not None:
                    return False
                if self._reused_managed_browser and self._browser_pid and not _pid_is_alive(self._browser_pid):
                    return False
            if not self._owns_browser:
                pinned_tid = self.target_id or self._created_target_id
                if not force_reconnect and self._cdp is not None:
                    return False
                if pinned_tid is None:
                    return False
            else:
                pinned_tid = self.target_id or (self._active_target_id if not allow_tab_switch else None)

            now = time.monotonic()
            if not force_reconnect and self._cdp is not None and min_interval_s > 0.0 and (now - self._last_tab_sync_ts) < min_interval_s:
                return False

            _, tabs = discover_tabs(port=self.port, timeout_s=0.6)
            self._last_tab_sync_ts = time.monotonic()
            tab = self._pick_active_tab(tabs, target_id=pinned_tid)
            if tab is None and not allow_tab_switch and self._active_target_id is not None:
                return False
            if tab is None and self._owns_browser and force_reconnect and self.target_id is None and allow_tab_switch:
                new_ws, new_tid = self._create_dedicated_tab(self.port)
                if new_ws:
                    tab = {"id": new_tid or "", "webSocketDebuggerUrl": new_ws, "url": "about:blank"}
            if tab is None:
                return False
            return self._connect_tab_locked(tab, force_reconnect=force_reconnect)

    def _call_cdp(self, method: str, params: dict | None = None, *, retry: bool = True) -> dict:
        allow_retry = bool(retry) and (method not in self._MUTATING_CDP_METHODS)
        with self._target_lock:
            if self._cdp is None and not (allow_retry and self.sync_active_target(force_reconnect=True, allow_tab_switch=False)):
                raise RuntimeError("CDPLiveSession not started")
            assert self._cdp is not None
            try:
                return self._cdp.call(method, params)
            except Exception as e:
                if allow_retry and self._is_reconnectable_cdp_error(e) and self.sync_active_target(force_reconnect=True, allow_tab_switch=False):
                    assert self._cdp is not None
                    return self._cdp.call(method, params)
                raise

    @staticmethod
    def _is_same_document_hash_nav(cur_href: str, target_url: str) -> bool:
        if not cur_href or not target_url:
            return False
        a = urlsplit(cur_href)
        b = urlsplit(target_url)
        if (a.scheme or "").lower() != (b.scheme or "").lower():
            return False
        if (a.netloc or "").lower() != (b.netloc or "").lower():
            return False
        if (a.path or "/") != (b.path or "/") or a.query != b.query:
            return False
        return bool(b.fragment or a.fragment) and (b.fragment != a.fragment)

    def navigate(self, url: str, timeout_s: float = 10.0, *, force_reload: bool = False) -> None:
        if not force_reload and self._owns_browser and self.port and self.target_id is None:
            _, tabs = discover_tabs(port=self.port, timeout_s=0.6)
            # Prefer the bound tab when multiple pages have the same URL.
            current = self._pick_active_tab(tabs, target_id=self._active_target_id)
            match = self._find_tab_by_url([current], url) if current else None
            if match is None:
                match = self._find_tab_by_url(tabs, url)
            if match is not None:
                active_tab = self._pick_active_tab(tabs)
                active_ws = str((active_tab or {}).get("webSocketDebuggerUrl") or (active_tab or {}).get("ws") or "")
                match_ws = str(match.get("webSocketDebuggerUrl") or match.get("ws") or "")
                match_id = str(match.get("id") or "") or None
                is_front_tab = bool(match_ws and match_ws == active_ws)
                if is_front_tab and match_ws == self._active_ws_url:
                    self.url = str(match.get("url") or url)
                    self._last_tab_sync_ts = time.monotonic()
                    return
                if match_ws:
                    activated = self._activate_tab(match_id) if match_id else False
                    connected = False
                    brought_to_front = False
                    with self._target_lock:
                        if self._connect_tab_locked(match):
                            self._last_tab_sync_ts = time.monotonic()
                            connected = True
                        elif match_ws == self._active_ws_url:
                            self._last_tab_sync_ts = time.monotonic()
                            connected = True
                        try:
                            if self._cdp is not None:
                                self._cdp.call("Page.bringToFront")
                                brought_to_front = True
                        except Exception:
                            pass
                    if not connected:
                        raise RuntimeError(f"Failed to connect to existing tab for {url!r}")
                    if not is_front_tab and not activated and not brought_to_front:
                        _, fresh_tabs = discover_tabs(port=self.port, timeout_s=0.6)
                        fresh_front = self._pick_active_tab(fresh_tabs)
                        fresh_ws = str((fresh_front or {}).get("webSocketDebuggerUrl") or (fresh_front or {}).get("ws") or "")
                        if fresh_ws != match_ws:
                            raise RuntimeError(f"Failed to activate existing tab for {url!r}")
                    self.url = str(match.get("url") or url)
                    return
        self.sync_active_target(min_interval_s=0.15)
        cur_href = ""
        try:
            cur_href = str(self.page_info().get("url") or "")
        except Exception:
            cur_href = ""
        cur_norm = normalize_page_url(cur_href) if cur_href else ""
        target_norm = normalize_page_url(url)
        same_doc_hash = self._is_same_document_hash_nav(cur_href, url)
        same_exact_url = (not force_reload) and bool(cur_norm) and (cur_norm == target_norm)
        pre_loader_id: str | None = None
        try:
            ft = self._call_cdp("Page.getFrameTree", retry=False)
            pre_loader_id = str(((ft or {}).get("frameTree") or {}).get("frame", {}).get("loaderId") or "") or None
        except Exception:
            pre_loader_id = None
        nav_tok: str | None = None
        if not same_doc_hash and not same_exact_url:
            try:
                nav_tok = f"n_{time.monotonic_ns()}"
                marker = self._call_cdp(
                    "Runtime.evaluate",
                    {"expression": f"window.__fastcua_nav_tok = {json.dumps(nav_tok)}", "returnByValue": False},
                    retry=False,
                )
                if marker.get("exceptionDetails") or (marker.get("result") or {}).get("value") != nav_tok:
                    nav_tok = None
            except Exception:
                nav_tok = None
        if force_reload and cur_norm and cur_norm == target_norm:
            res = self._call_cdp("Page.reload", {"ignoreCache": True}, retry=False)
        else:
            res = self._call_cdp("Page.navigate", {"url": url}, retry=False)
        err_text = (res or {}).get("errorText")
        if err_text:
            raise RuntimeError(f"CDP navigation to {url!r} failed: {err_text}")

        deadline = time.monotonic() + max(0.2, float(timeout_s))
        ready = False
        last_href = ""
        last_eval: dict | None = None
        while time.monotonic() < deadline:
            ev = self._call_cdp(
                "Runtime.evaluate",
                {
                    "expression": "JSON.stringify({rs: document.readyState, href: location.href, tok: window.__fastcua_nav_tok || ''})",
                    "returnByValue": True,
                },
            )
            last_eval = ev if isinstance(ev, dict) else None
            if isinstance(ev, dict) and ev.get("exceptionDetails"):
                time.sleep(0.05)
                continue
            val = ((ev or {}).get("result") or {}).get("value")
            if not isinstance(val, str):
                time.sleep(0.05)
                continue
            try:
                st = json.loads(val)
            except Exception:
                time.sleep(0.05)
                continue
            if not isinstance(st, dict):
                time.sleep(0.05)
                continue
            rs = str(st.get("rs") or "")
            href = str(st.get("href") or "")
            tok = str(st.get("tok") or "")
            last_href = href
            if href.startswith("chrome-error://"):
                raise RuntimeError(f"CDP navigation to {url!r} landed on browser error page ({href})")
            if same_doc_hash or same_exact_url:
                href_norm = normalize_page_url(href) if href else ""
                if href_norm != target_norm:
                    time.sleep(0.05)
                    continue
            else:
                if nav_tok is not None:
                    if tok == nav_tok:
                        time.sleep(0.05)
                        continue
                else:
                    committed = False
                    if pre_loader_id is not None:
                        try:
                            ft_now = self._call_cdp("Page.getFrameTree", retry=False)
                            cur_lid = str(((ft_now or {}).get("frameTree") or {}).get("frame", {}).get("loaderId") or "") or None
                            if cur_lid and cur_lid != pre_loader_id:
                                committed = True
                        except Exception:
                            pass
                    if not committed and not force_reload and href:
                        committed = normalize_page_url(href) == target_norm and cur_norm != target_norm
                    if not committed:
                        time.sleep(0.05)
                        continue
            if rs in ("interactive", "complete") and (url == "about:blank" or href not in ("", "about:blank")):
                ready = True
                break
            time.sleep(0.05)

        if not ready:
            raise RuntimeError(
                f"CDP navigation to {url!r} did not complete within {timeout_s:.1f}s "
                f"(last href={last_href!r}, last eval={last_eval!r})"
            )
        self.url = last_href or url
        if self.show_cursor:
            try:
                self._call_cdp("Runtime.evaluate", {"expression": _CURSOR_OVERLAY_JS})
            except Exception:
                pass

    def _eval_js(self, expr: str, *, read_only: bool = True):
        self.sync_active_target(min_interval_s=0.15)
        res = self._call_cdp(
            "Runtime.evaluate",
            {
                "expression": expr,
                "returnByValue": True,
                "awaitPromise": True,
            },
            retry=read_only,
        )
        if isinstance(res, dict) and res.get("exceptionDetails"):
            exc = res["exceptionDetails"]
            desc = (exc.get("exception") or {}).get("description") or str(exc)
            raise RuntimeError(f"JS exception: {desc}")
        return ((res or {}).get("result") or {}).get("value")

    def _set_cursor_visible(self, visible: bool) -> None:
        if self._cdp is None:
            return
        try:
            self._call_cdp(
                "Runtime.evaluate",
                {
                    "expression": f"window.__fastcua_set_cursor_visible && window.__fastcua_set_cursor_visible({'true' if visible else 'false'})",
                    "returnByValue": False,
                },
            )
        except Exception:
            pass

    def reveal_for_user(self) -> bool:
        if self._cdp is None or self.headless:
            return False
        self._cursor_hidden_for_user = True
        cur_front = _frontmost_app_pid()
        if cur_front and cur_front != self._browser_pid:
            self._prev_front_pid = cur_front
        if self._browser_pid:
            _set_pid_hidden(self._browser_pid, False)
            self.sync_active_target(min_interval_s=0.0)
            self._set_cursor_visible(False)
            try:
                wb = self._call_cdp("Browser.getWindowForTarget")
                wid = wb.get("windowId")
                b = wb.get("bounds") or {}
                if wid is not None:
                    if b.get("windowState") == "minimized" or float(b.get("left", 0)) < -500 or float(b.get("top", 0)) < -500:
                        self._call_cdp(
                            "Browser.setWindowBounds",
                            {
                                "windowId": wid,
                                "bounds": {"left": 120, "top": 80, "width": self.width, "height": self.height, "windowState": "normal"},
                            },
                        )
            except Exception:
                pass
            try:
                self._call_cdp("Page.bringToFront")
            except Exception:
                pass
            _activate_pid(self._browser_pid)
            return True
        try:
            self._call_cdp("Page.bringToFront")
            return True
        except Exception:
            return False

    def hide_for_background(self) -> bool:
        self._cursor_hidden_for_user = False
        if self._cdp is None and not self.sync_active_target(force_reconnect=True):
            return False
        self.sync_active_target(min_interval_s=0.0)
        self._set_cursor_visible(True)
        if self._browser_pid and not self.headless:
            _set_pid_hidden(self._browser_pid, True)
            if self._prev_front_pid and self._prev_front_pid != self._browser_pid:
                _activate_pid(self._prev_front_pid)
            return True
        return False

    def is_alive(self) -> bool:
        if self._cdp is None:
            return False
        if self._owns_browser and self._proc is not None and self._proc.poll() is not None:
            return False
        if self._owns_browser and self._proc is None and self._browser_pid:
            if not _pid_is_alive(self._browser_pid):
                return False
        pinned_tid = self.target_id or self._active_target_id or self._created_target_id
        if self.port and pinned_tid:
            for attempt in range(2):
                try:
                    found_port, tabs = discover_tabs(port=self.port, timeout_s=0.4)
                except Exception:
                    if attempt == 0:
                        time.sleep(0.1)
                        continue
                    return False
                if found_port is None:
                    if attempt == 0:
                        time.sleep(0.1)
                        continue
                    return False
                return self._pick_active_tab(tabs, target_id=pinned_tid) is not None
        return True

    def has_live_window(self) -> bool:
        if not self.is_alive():
            return False
        if not self.port:
            return True
        found_port, tabs = discover_tabs(port=self.port, timeout_s=0.6)
        if found_port is None:
            return False
        if self._owns_browser:
            return self._pick_active_tab(tabs, target_id=self.target_id) is not None
        pinned = self.target_id or self._created_target_id
        if pinned:
            return self._pick_active_tab(tabs, target_id=pinned) is not None
        return bool(tabs)

    def page_info(self) -> dict[str, str]:
        if self._cdp is None:
            return {"title": "", "url": self.url}
        try:
            val = self._eval_js("JSON.stringify({title: document.title || '', url: location.href || ''})")
            if isinstance(val, str):
                parsed = json.loads(val)
                if isinstance(parsed, dict):
                    return {
                        "title": str(parsed.get("title") or ""),
                        "url": str(parsed.get("url") or self.url),
                    }
        except Exception:
            pass
        return {"title": "", "url": self.url}

    def dom_ax_nodes(self, limit: int = 120) -> list[ax.AXNode]:
        if self._cdp is None:
            return []
        try:
            raw = self._eval_js(f"({_DOM_AX_JS})({int(limit)})")
        except Exception:
            return []
        if not isinstance(raw, list):
            return []
        nodes: list[ax.AXNode] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            r = item.get("rect")
            rect = None
            if isinstance(r, (list, tuple)) and len(r) >= 4:
                try:
                    x, y, w, h = float(r[0]), float(r[1]), float(r[2]), float(r[3])
                    if w > 0 and h > 0:
                        rect = Rect(x, y, w, h)
                except (TypeError, ValueError):
                    rect = None
            nodes.append(
                ax.AXNode(
                    element=None,
                    role=str(item.get("role") or "AXGroup"),
                    title=str(item.get("title") or ""),
                    desc=str(item.get("desc") or ""),
                    value=str(item.get("value") or ""),
                    ident=str(item.get("ident") or ""),
                    rect=rect,
                    depth=1,
                    actions=(),
                    placeholder=str(item.get("placeholder") or ""),
                    enabled=bool(item.get("enabled", True)),
                )
            )
        return nodes

    def page_text(self, limit: int = 8000) -> str:
        if self._cdp is None:
            return ""
        try:
            val = self._eval_js(f"(document.body && document.body.innerText || '').slice(0, {int(limit)})")
            return str(val or "")
        except Exception:
            return ""

    def run_cdp_op(
        self,
        op: str = "dom",
        *,
        selector: str = "",
        text: str = "",
        value: str = "",
        url: str = "",
        expression: str = "",
    ) -> tuple[bool, str]:
        if self._cdp is None:
            return False, "CDPLiveSession not started"
        op_low = (op or "dom").strip().lower()
        try:
            if op_low == "tabs":
                if self._owns_browser and self.port:
                    _, tabs = discover_tabs(port=self.port, timeout_s=0.6)
                    if tabs:
                        summary = [{"index": i, "title": t.get("title", ""), "url": t.get("url", "")} for i, t in enumerate(tabs)]
                        return True, json.dumps({"port": self.port, "tabs": summary}, ensure_ascii=False)
                pinfo = self.page_info()
                return True, json.dumps(
                    {"port": self.port, "tabs": [{"index": 0, "title": pinfo["title"], "url": pinfo["url"]}]},
                    ensure_ascii=False,
                )
            if op_low == "navigate":
                if not url:
                    return False, "cdp navigate requires url"
                self.navigate(url)
                return True, f"navigated to {url}"
            if op_low == "dom":
                data = self._eval_js(_DOM_EXTRACT_JS)
                return True, json.dumps(data, ensure_ascii=False)[:2400]
            if op_low == "text":
                return True, self.page_text(2400)
            if op_low == "click":
                res = self._eval_js(_js_click(selector=selector, text=text), read_only=False)
                if isinstance(res, dict) and res.get("ok"):
                    return True, f"clicked {res.get('tag')} {res.get('text', '')!r}"
                return False, f"cdp click failed: {(res or {}).get('error', 'unknown')}"
            if op_low == "type":
                res = self._eval_js(_js_type(selector=selector, value=value, label=text), read_only=False)
                if isinstance(res, dict) and res.get("ok"):
                    return True, f"typed into {res.get('tag')}"
                return False, f"cdp type failed: {(res or {}).get('error', 'unknown')}"
            if op_low == "eval":
                if not expression:
                    return False, "cdp eval requires expression"
                val = self._eval_js(expression, read_only=False)
                out = json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val
                return True, out[:1600]
            return False, f"unsupported cdp op: {op_low!r} (use tabs|dom|text|click|type|navigate|eval)"
        except Exception as e:
            return False, f"cdp error: {e}"

    def _viewport_size(self) -> tuple[float, float]:
        try:
            res = self._call_cdp("Page.getLayoutMetrics")
            vp = res.get("cssVisualViewport") or res.get("visualViewport") or {}
            cw = float(vp.get("clientWidth") or 0)
            ch = float(vp.get("clientHeight") or 0)
            if cw > 0 and ch > 0:
                return cw, ch
        except Exception:
            pass
        return float(self.width), float(self.height)

    def _capture_visible_window(self) -> tuple[Frame, dict] | None:
        if not self._browser_pid or self.headless:
            return None
        try:
            from .bg_macos import capture_window_by_id, window_info_for_pid
            wi = window_info_for_pid(self._browser_pid, prefer_frontmost=True)
            if wi is None or wi.window_id <= 0:
                return None
            frame = capture_window_by_id(wi.window_id, wi.bounds)
            if frame.width < 60 or frame.height < 60:
                return None
            return frame, {
                "backend": "cdp",
                "app": "Chrome (CDP)",
                "bundle": "fastcua.cdp",
                "window_title": wi.title or "",
                "url": self.url or "",
                "port": self.port,
                "window_rect": frame.screen_rect,
                "mirror_source": "window",
            }
        except Exception:
            return None

    def capture_for_preview(self) -> tuple[Frame, dict]:
        # A different tab/window may be frontmost, even in the same process.
        return self.capture()

    def capture(self, *, prefer_window: bool = False, allow_window_fallback: bool = False) -> tuple[Frame, dict]:
        if prefer_window:
            win_cap = self._capture_visible_window()
            if win_cap is not None:
                return win_cap
        if self._cdp is None and not self.sync_active_target(force_reconnect=True):
            if allow_window_fallback:
                win_cap = self._capture_visible_window()
                if win_cap is not None:
                    return win_cap
            raise RuntimeError("CDPLiveSession not started")
        self.sync_active_target(min_interval_s=0.15)
        try:
            res = self._call_cdp(
                "Page.captureScreenshot",
                {
                    "format": "jpeg",
                    "quality": self.jpeg_quality,
                    "fromSurface": True,
                },
            )
        except Exception:
            if allow_window_fallback:
                win_cap = self._capture_visible_window()
                if win_cap is not None:
                    return win_cap
            raise
        raw = base64.b64decode(res["data"])
        rgb = _decode_image_bytes(raw)
        h, w = rgb.shape[:2]
        cw, ch = self._viewport_size()
        sx = w / max(1.0, cw)
        sy = h / max(1.0, ch)
        frame = Frame(rgb, 0.0, 0.0, sx, time.monotonic(), sy)
        pinfo = self.page_info()
        if pinfo.get("url"):
            self.url = pinfo["url"]
        return frame, {
            "backend": "cdp",
            "app": "Chrome (CDP)",
            "bundle": "fastcua.cdp",
            "window_title": pinfo["title"],
            "url": pinfo["url"],
            "port": self.port,
            "viewport": (cw, ch),
            "window_rect": frame.screen_rect,
        }

    def close(self, *, terminate_browser: bool | None = None) -> None:
        with self._target_lock:
            if self._cdp is not None:
                try:
                    self._cdp.close()
                except Exception:
                    pass
                self._cdp = None
            self._active_ws_url = None
            self._active_target_id = None
        if self._created_target_id and self.port and not self._owns_browser:
            try:
                scheme = "http"
                urllib.request.urlopen(
                    f"{scheme}://127.0.0.1:{int(self.port)}/json/close/{self._created_target_id}",
                    timeout=1.0,
                ).read()
            except Exception:
                pass
            self._created_target_id = None
        should_term = (
            terminate_browser is True
            or (
                terminate_browser is None
                and self._owns_browser
                and not self._managed_singleton
                and not self._reused_managed_browser
                and self._proc is not None
            )
        )
        if should_term:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
            elif self._browser_pid:
                _terminate_pid_gracefully(self._browser_pid)
            if self._managed_singleton:
                _clear_managed_browser_state(self.managed_home, only_pid=self._browser_pid)
            self._browser_pid = None
        if self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def __enter__(self) -> "CDPLiveSession":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()
