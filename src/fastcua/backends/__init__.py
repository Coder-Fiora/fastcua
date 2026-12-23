"""Cross-platform backend abstraction for fastcua (macOS native + Windows backend)."""
from __future__ import annotations

import sys
from typing import Any, Protocol, runtime_checkable

from ..geometry import Frame, Rect


@runtime_checkable
class PlatformBackend(Protocol):
    """Minimal OS-specific surface required by fastcua's perception, input, and scripting layers."""

    name: str

    def virtual_screen(self) -> Rect: ...
    def monitors(self) -> list[Rect]: ...
    def capture(self, region: Rect | None = None) -> Frame: ...
    def frontmost_window(self) -> tuple[Rect | None, dict[str, Any]]: ...
    def is_screen_locked(self) -> bool: ...
    def route_script_task(self, task: str) -> dict[str, Any] | None: ...
    def run_native_script(self, script: str, timeout_s: float = 15.0) -> tuple[bool, str]: ...


def get_backend(platform_name: str | None = None) -> PlatformBackend:
    """Return the PlatformBackend matching the current (or requested) OS."""
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        from .windows import WindowsBackend
        return WindowsBackend()
    from .macos import MacOSBackend
    return MacOSBackend()


__all__ = ["PlatformBackend", "get_backend"]
