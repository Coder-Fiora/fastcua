"""Safety brakes: failsafe corner, kill hotkey, pause on user input, dangerous-action confirmation."""
from __future__ import annotations

from contextlib import contextmanager
import re
import threading
import time

import Quartz as Q


class Aborted(Exception):
    pass


DANGEROUS = re.compile(
    r"(?:删除|移除|清空|发送|支付|付款|购买|下单|提交(?:订单|支付|付款|转账|申请|结算)|转账|确认付款|注销|格式化|卸载|"
    r"(?:拖[动到至]?|移[动到至]?|扔[到进]?|放入)废纸篓)|"
    r"\b(?:delete|deleted|remove|removed|erase|destroy|send|sending|pay|paying|payment|"
    r"purchase|buy|checkout|submit\s+(?:order|payment|transfer|purchase|checkout|application)|transfer|uninstall|empty\s+trash|move\s+to\s+trash|"
    r"factory\s+reset|reset\s+(?:(?:all|to)\s+)?factory(?:\s+settings)?|"
    r"format\s+(?:disk|drive|partition|volume|usb|sd|card)|quick\s+format|erase\s+and\s+format|"
    r"wipe\s+(?:disk|drive|data|all|device)|rm\s+-[a-z]*[rf][a-z]*)\b",
    re.I,
)
_CALC_KEYPAD_SAFE = {"删除", "delete", "清除", "全部清除", "clear", "clear all"}
DANGEROUS_SHELL = re.compile(
    r"(?:\bsudo\b|\brm\s+-[a-z]*[rf][a-z]*\b|\bmkfs\b|\bdd\s+if=|\bshutdown\b|\breboot\b|"
    r"\bdiskutil\s+(?:erase|apfs\s+delete|partition)|\b(?:curl|wget)\b[^|\n]*\|\s*(?:ba|z)?sh\b|"
    r"\bchmod\s+-R\b|\bchown\s+-R\b|\bkillall\b|\blaunchctl\s+(?:unload|remove|bootout)\b|>\s*/dev/)",
    re.I,
)
DANGEROUS_APPLESCRIPT = re.compile(
    r"(?:\bempty\s+trash\b|\bdelete\b|\bshut\s+down\b|\brestart\b|\blog\s+out\b|"
    r"\bwith\s+administrator\s+privileges\b|"
    r"\bsend\s+(?:the\s+)?(?:message|outgoing|mail)\b|\berase\b|\bremove\b)",
    re.I,
)


def looks_dangerous(*texts: str | None, bundle: str = "") -> bool:
    for t in texts:
        if not t or not DANGEROUS.search(t):
            continue
        if bundle == "com.apple.calculator" and t.strip().lower() in _CALC_KEYPAD_SAFE:
            continue
        return True
    return False


def looks_dangerous_shell(cmd: str | None) -> bool:
    if not cmd:
        return False
    return bool(DANGEROUS_SHELL.search(cmd) or DANGEROUS.search(cmd))


def looks_dangerous_applescript(script: str | None) -> bool:
    if not script:
        return False
    return bool(DANGEROUS_APPLESCRIPT.search(script) or DANGEROUS_SHELL.search(script))


class Safety:
    def __init__(self, failsafe_corner: bool = True, pause_on_user_input: bool = True,
                 confirm_dangerous: bool = True, confirm_fn=None):
        self.failsafe_corner = failsafe_corner
        self.pause_on_user_input = pause_on_user_input
        self.confirm_dangerous = confirm_dangerous
        self.confirm_fn = confirm_fn or self._tty_confirm
        self._last_inject = 0.0
        self._killed = threading.Event()
        self._stop_lock = threading.Lock()
        self._request = threading.local()
        self.stop_epoch = 0
        self._listener = None

    # called by Input on every injected event
    def note_inject(self) -> None:
        self._last_inject = time.monotonic()

    def kill(self) -> None:
        with self._stop_lock:
            self.stop_epoch += 1
            self._killed.set()

    @contextmanager
    def request(self, epoch: int):
        """Do not let setup/reset rearm an RPC cancelled while it was in flight."""
        self._request.epoch = epoch
        try:
            self.check_cancelled()
            yield
        finally:
            del self._request.epoch

    def check_cancelled(self) -> None:
        if getattr(self._request, "epoch", self.stop_epoch) != self.stop_epoch:
            raise Aborted("request cancelled by stop")

    def reset(self) -> None:
        with self._stop_lock:
            self.check_cancelled()
            self._killed.clear()

    def start_hotkey(self, combo: str = "<ctrl>+<alt>+<cmd>+k") -> bool:
        """Global kill hotkey (needs Input Monitoring permission; silently skipped otherwise)."""
        try:
            preflight = getattr(Q, "CGPreflightListenEventAccess", None)
            if callable(preflight) and not preflight():
                return False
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
        self.check_cancelled()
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
            print(f"\n[safety] 非交互终端已拦截高危操作: {description}（确认无风险请加 --yes-dangerous）", flush=True)
            return False
        return ans.strip().lower() in ("y", "yes")
