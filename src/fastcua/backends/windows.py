"""Windows PlatformBackend (PowerShell script router + Win32/mss/UIAutomation hooks).

Keeps zero hard Windows-only import requirements so it can be imported and tested on macOS/Linux;
Win32 APIs (`ctypes.windll.user32`) and optional packages (`mss`, `uiautomation`) are loaded lazily.
"""
from __future__ import annotations

import re
import subprocess
from typing import Any

from ..geometry import Frame, Rect

_COMPOUND_RE = re.compile(
    r"(?:然后|接着|并且|点击|单击|双击|右键|拖拽|滚动|填写|登录|\band\s+then\b|\b(?:click|drag|scroll|type\s+into|log\s*in)\b)",
    re.I,
)
_URL_RE = re.compile(r"(https?://[^\s'\"<>]+)", re.I)


def _ps_quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


class WindowsBackend:
    name = "windows"

    def virtual_screen(self) -> Rect:
        import ctypes
        u32 = ctypes.windll.user32  # type: ignore[attr-defined]
        return Rect(
            float(u32.GetSystemMetrics(76)),
            float(u32.GetSystemMetrics(77)),
            float(u32.GetSystemMetrics(78)),
            float(u32.GetSystemMetrics(79)),
        )

    def monitors(self) -> list[Rect]:
        import mss
        with mss.mss() as sct:
            return [
                Rect(float(m["left"]), float(m["top"]), float(m["width"]), float(m["height"]))
                for m in sct.monitors[1:]
            ]

    def capture(self, region: Rect | None = None) -> Frame:
        import mss
        import numpy as np
        reg = region or self.virtual_screen()
        with mss.mss() as sct:
            shot = sct.grab({"left": int(reg.x), "top": int(reg.y), "width": int(reg.w), "height": int(reg.h)})
            arr = np.asarray(shot)[:, :, :3][:, :, ::-1].copy()  # BGRA -> RGB
        return Frame(arr, reg.x, reg.y, 1.0)

    def frontmost_window(self) -> tuple[Rect | None, dict[str, Any]]:
        import ctypes
        from ctypes import wintypes
        u32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = u32.GetForegroundWindow()
        if not hwnd:
            return None, {"app": "", "bundle": "", "window_title": "", "pid": 0}
        buf = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(hwnd, buf, 512)
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        rect = wintypes.RECT()
        u32.GetWindowRect(hwnd, ctypes.byref(rect))
        r = Rect(float(rect.left), float(rect.top), float(rect.right - rect.left), float(rect.bottom - rect.top))
        return r, {"app": buf.value, "bundle": "", "window_title": buf.value, "pid": int(pid.value)}

    def is_screen_locked(self) -> bool:
        try:
            import ctypes
            u32 = ctypes.windll.user32  # type: ignore[attr-defined]
            return u32.GetForegroundWindow() == 0
        except Exception:
            return False

    def route_script_task(self, task: str) -> dict[str, Any] | None:
        """Deterministic PowerShell task router for single-intent Windows tasks."""
        raw = " ".join((task or "").strip().split())
        if not raw or len(raw) > 300 or _COMPOUND_RE.search(raw):
            return None
        low = raw.lower()

        m_url = _URL_RE.search(raw)
        if m_url and re.search(r"(?:打开|访问|前往|\bopen\b|\bvisit\b|\bgo\s+to\b)", low):
            url = m_url.group(1).rstrip(".,;!?。，；！？)")
            return {
                "kind": "powershell",
                "command": f"Start-Process {_ps_quote(url)}",
                "category": "url",
                "reason": "open URL via Start-Process",
                "dangerous": False,
            }

        if re.search(r"^(?:读取|查看|获取)?\s*(?:系统)?剪贴板(?:内容)?$|^(?:get|read|show)\s+(?:the\s+)?clipboard$", low):
            return {
                "kind": "powershell",
                "command": "Get-Clipboard",
                "category": "clipboard",
                "reason": "read Windows clipboard via Get-Clipboard",
                "dangerous": False,
            }

        m_copy = re.match(
            r"^(?:把|将)\s*(.+?)\s*(?:复制到|拷贝到|写入)(?:系统)?剪贴板$|"
            r"^(?:copy|put)\s+['\"]?(.+?)['\"]?\s+(?:to|into)\s+(?:the\s+)?clipboard$",
            raw,
            re.I,
        )
        if m_copy:
            payload = (m_copy.group(1) or m_copy.group(2) or "").strip()
            if payload:
                return {
                    "kind": "powershell",
                    "command": f"Set-Clipboard -Value {_ps_quote(payload)}",
                    "category": "clipboard",
                    "reason": "write Windows clipboard via Set-Clipboard",
                    "dangerous": False,
                }

        m_path = re.search(r"([A-Za-z]:\\[^\s'\"<>]+)", raw)
        if m_path and re.search(r"(?:打开|定位|资源管理器|\bopen\b|\breveal\b|\bexplorer\b)", low):
            p = m_path.group(1).rstrip(".,;!?。，；！？)")
            return {
                "kind": "powershell",
                "command": f"explorer.exe {_ps_quote(p)}",
                "category": "explorer",
                "reason": "open path in Windows Explorer",
                "dangerous": False,
            }
        return None

    def run_native_script(self, script: str, timeout_s: float = 15.0) -> tuple[bool, str]:
        code = (script or "").strip()
        if not code:
            return False, "powershell requires non-empty script"
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", code],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            out = ((proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")).strip()
            if len(out) > 800:
                out = out[:800] + "...(truncated)"
            ok = proc.returncode == 0
            return ok, out or ("ok" if ok else f"exit {proc.returncode}")
        except Exception as e:
            return False, f"powershell error: {e}"
