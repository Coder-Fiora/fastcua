"""Safety brakes: failsafe corner, kill hotkey, pause on user input, dangerous-action confirmation."""
from __future__ import annotations

import re
import threading
import time

import Quartz as Q


class Aborted(Exception):
    pass


DANGEROUS = re.compile(
    r"(删除|移除|清空|发送|支付|付款|购买|下单|提交|转账|确认付款|注销|格式化|卸载|"
    r"delete|remove|erase|send|pay|purchase|buy|checkout|submit|transfer|uninstall|format|empty trash)",
    re.I,
)


def looks_dangerous(*texts: str | None) -> bool:
    return any(t and DANGEROUS.search(t) for t in texts)


class Safety:
    def __init__(self, failsafe_corner: bool = True, pause_on_user_input: bool = True,
                 confirm_dangerous: bool = True, confirm_fn=None):
        self.failsafe_corner = failsafe_corner
        self.pause_on_user_input = pause_on_user_input
        self.confirm_dangerous = confirm_dangerous
        self.confirm_fn = confirm_fn or self._tty_confirm
        self._last_inject = 0.0
        self._killed = threading.Event()
        self._listener = None

    # called by Input on every injected event
    def note_inject(self) -> None:
        self._last_inject = time.monotonic()

    def kill(self) -> None:
        self._killed.set()

    def start_hotkey(self, combo: str = "<ctrl>+<alt>+<cmd>+k") -> bool:
        """Global kill hotkey (needs Input Monitoring permission; silently skipped otherwise)."""
        try:
            from pynput import keyboard
            self._listener = keyboard.GlobalHotKeys({combo: self.kill})
            self._listener.daemon = True
            self._listener.start()
            return True
        except Exception:
            return False

    def stop(self) -> None:
        if self._listener:
            try:
                self._listener.stop()
            except Exception:
                pass

    @staticmethod
    def _seconds_since_hid_input() -> float:
        return float(Q.CGEventSourceSecondsSinceLastEventType(
            Q.kCGEventSourceStateHIDSystemState, Q.kCGAnyInputEventType))

    def user_active(self, margin: float = 0.08, active_window_s: float = 0.35) -> bool:
        """True only if HID input happened very recently AND wasn't our own injection."""
        idle = self._seconds_since_hid_input()
        if idle > active_window_s:
            return False
        if self._last_inject:
            since_ours = time.monotonic() - self._last_inject
            return idle + margin < since_ours
        return True

    def check(self) -> bool:
        """Call before every action. Returns True if we paused for user input."""
        if self._killed.is_set():
            raise Aborted("kill hotkey pressed")
        if self.failsafe_corner:
            p = Q.CGEventGetLocation(Q.CGEventCreate(None))
            if p.x <= 2 and p.y <= 2:
                raise Aborted("failsafe: mouse moved to top-left corner")
        if self.pause_on_user_input and self.user_active():
            t0 = time.monotonic()
            print("[safety] user input detected — pausing until idle 0.8s ...", flush=True)
            while self._seconds_since_hid_input() < 0.8:
                if self._killed.is_set():
                    raise Aborted("kill hotkey pressed")
                if time.monotonic() - t0 > 120:
                    raise Aborted("user kept interacting; aborting")
                time.sleep(0.05)
            self._last_inject = time.monotonic()
            # re-check failsafe after the pause
            p = Q.CGEventGetLocation(Q.CGEventCreate(None))
            if self.failsafe_corner and p.x <= 2 and p.y <= 2:
                raise Aborted("failsafe: mouse moved to top-left corner")
            return True
        return False

    def approve(self, description: str, flagged: bool) -> bool:
        if not (flagged and self.confirm_dangerous):
            return True
        return self.confirm_fn(description)

    @staticmethod
    def _tty_confirm(description: str) -> bool:
        try:
            ans = input(f"\n[safety] 高危操作需要确认: {description}\n继续执行? [y/N] ")
        except EOFError:
            return False
        return ans.strip().lower() in ("y", "yes")
