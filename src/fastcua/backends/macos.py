"""macOS PlatformBackend delegating to fastcua's native PyObjC + Objective-C modules."""
from __future__ import annotations

from typing import Any

from ..geometry import Frame, Rect


class MacOSBackend:
    name = "macos"

    def virtual_screen(self) -> Rect:
        from ..capture import virtual_screen
        return virtual_screen()

    def monitors(self) -> list[Rect]:
        from ..capture import monitors
        return monitors()

    def capture(self, region: Rect | None = None) -> Frame:
        from ..capture import capture
        return capture(region)

    def frontmost_window(self) -> tuple[Rect | None, dict[str, Any]]:
        from ..capture import frontmost_window
        return frontmost_window()

    def is_screen_locked(self) -> bool:
        from ..capture import is_screen_locked
        return is_screen_locked()

    def route_script_task(self, task: str) -> dict[str, Any] | None:
        from .. import scripting
        r = scripting.route_task(task)
        if r is None:
            return None
        return {
            "kind": r.kind,
            "command": r.command,
            "category": r.category,
            "reason": r.reason,
            "dangerous": r.dangerous,
        }

    def run_native_script(self, script: str, timeout_s: float = 15.0) -> tuple[bool, str]:
        from .. import scripting
        return scripting.run_applescript(script, timeout_s=timeout_s)
