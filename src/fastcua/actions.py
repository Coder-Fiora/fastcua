"""Low-latency input injection via CoreGraphics events (no pyautogui overhead, zero move duration).

Priority used by the executor: AX control action > keyboard shortcut > synthetic mouse/keyboard.
"""
from __future__ import annotations

import threading
import time

import Quartz as Q
from AppKit import NSPasteboard, NSPasteboardTypeString

MAGIC = 0xFA57C0A  # tag on every injected event (lets us tell agent input from user input)

KEYCODES: dict[str, int] = {
    **{c: k for c, k in zip("asdfhgzxcv", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])},
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
    "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32,
    "[": 33, "i": 34, "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44,
    "n": 45, "m": 46, ".": 47, "`": 50,
    "return": 36, "enter": 36, "tab": 48, "space": 49, "backspace": 51, "delete": 51, "del": 51, "escape": 53, "esc": 53,
    "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101,
    "f10": 109, "f11": 103, "f12": 111,
}
MODS: dict[str, tuple[int, int]] = {  # name -> (flag mask, keycode)
    "cmd": (Q.kCGEventFlagMaskCommand, 55), "command": (Q.kCGEventFlagMaskCommand, 55),
    "shift": (Q.kCGEventFlagMaskShift, 56),
    "alt": (Q.kCGEventFlagMaskAlternate, 58), "opt": (Q.kCGEventFlagMaskAlternate, 58), "option": (Q.kCGEventFlagMaskAlternate, 58),
    "ctrl": (Q.kCGEventFlagMaskControl, 59), "control": (Q.kCGEventFlagMaskControl, 59),
    "fn": (Q.kCGEventFlagMaskSecondaryFn, 63),
}


class Input:
    def __init__(self, click_hold_ms: float = 12, on_inject=None):
        self.hold = click_hold_ms / 1000
        self.on_inject = on_inject or (lambda: None)
        self._src = Q.CGEventSourceCreate(Q.kCGEventSourceStateHIDSystemState)
        self._pb_lock = threading.Lock()
        self._pb_saved: list[dict] | None = None
        self._pb_last_text: str | None = None
        self._pb_timer: threading.Timer | None = None

    # ---------------- low level ----------------
    def _post(self, ev) -> None:
        Q.CGEventSetIntegerValueField(ev, Q.kCGEventSourceUserData, MAGIC)
        Q.CGEventPost(Q.kCGHIDEventTap, ev)
        self.on_inject()

    @staticmethod
    def mouse_pos() -> tuple[float, float]:
        p = Q.CGEventGetLocation(Q.CGEventCreate(None))
        return float(p.x), float(p.y)

    # ---------------- mouse ----------------
    def move(self, x: float, y: float) -> None:
        self._post(Q.CGEventCreateMouseEvent(self._src, Q.kCGEventMouseMoved, (x, y), Q.kCGMouseButtonLeft))

    def click(self, x: float, y: float, button: str = "left", count: int = 1) -> None:
        if button == "right":
            down_t, up_t, btn = Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight
        else:
            down_t, up_t, btn = Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft
        self.move(x, y)  # instant teleport; one move event so hover-sensitive apps register position
        for i in range(1, count + 1):
            d = Q.CGEventCreateMouseEvent(self._src, down_t, (x, y), btn)
            Q.CGEventSetIntegerValueField(d, Q.kCGMouseEventClickState, i)
            self._post(d)
            time.sleep(self.hold)
            u = Q.CGEventCreateMouseEvent(self._src, up_t, (x, y), btn)
            Q.CGEventSetIntegerValueField(u, Q.kCGMouseEventClickState, i)
            self._post(u)
            if i < count:
                time.sleep(self.hold)

    def scroll(self, x: float, y: float, dy: int = -5, dx: int = 0) -> None:
        """dy < 0 scrolls content down (wheel toward user); dx < 0 scrolls content right."""
        self.move(x, y)
        ev = Q.CGEventCreateScrollWheelEvent(self._src, Q.kCGScrollEventUnitLine, 2, int(dy), int(dx))
        self._post(ev)

    def drag(self, x1: float, y1: float, x2: float, y2: float, duration_ms: float = 180.0, steps: int = 12) -> None:
        """Smooth mouse press-drag-release (for sliders, canvas, splitters, reordering)."""
        n = max(2, int(steps))
        step_sleep = max(0.002, (float(duration_ms) / 1000.0) / n)
        self.move(x1, y1)
        d = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseDown, (x1, y1), Q.kCGMouseButtonLeft)
        self._post(d)
        time.sleep(max(0.01, self.hold))
        for i in range(1, n):
            t = i / n
            xi = x1 + (x2 - x1) * t
            yi = y1 + (y2 - y1) * t
            m = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseDragged, (xi, yi), Q.kCGMouseButtonLeft)
            self._post(m)
            time.sleep(step_sleep)
        m_end = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseDragged, (x2, y2), Q.kCGMouseButtonLeft)
        self._post(m_end)
        time.sleep(max(0.005, self.hold))
        u = Q.CGEventCreateMouseEvent(self._src, Q.kCGEventLeftMouseUp, (x2, y2), Q.kCGMouseButtonLeft)
        self._post(u)

    # ---------------- keyboard ----------------
    def _key(self, code: int, down: bool, flags: int = 0) -> None:
        ev = Q.CGEventCreateKeyboardEvent(self._src, code, down)
        Q.CGEventSetFlags(ev, flags)
        self._post(ev)

    def hotkey(self, *keys: str) -> None:
        """hotkey('cmd','shift','s') / hotkey('return'). Modifiers applied as flags."""
        keys = tuple(k.lower().strip() for k in keys if k and k.strip())
        if not keys:
            raise ValueError("hotkey requires at least one key")
        flags, mod_codes, main = 0, [], []
        for k in keys:
            if k in MODS:
                f, c = MODS[k]
                flags |= f
                mod_codes.append(c)
            else:
                main.append(k)
        for k in main:
            if k not in KEYCODES:
                raise ValueError(f"unknown key {k!r}")
        for c in mod_codes:
            self._key(c, True, flags)
        for k in main:
            self._key(KEYCODES[k], True, flags)
            self._key(KEYCODES[k], False, flags)
        for c in reversed(mod_codes):
            self._key(c, False, 0)

    def type_unicode(self, text: str, chunk: int = 1) -> None:
        """Inject text as unicode payloads: bypasses active IME, chunk=1 for max app compatibility."""
        for i in range(0, len(text), chunk):
            part = text[i:i + chunk]
            n = len(part.encode("utf-16-le")) // 2
            for down in (True, False):
                ev = Q.CGEventCreateKeyboardEvent(self._src, 0, down)
                Q.CGEventKeyboardSetUnicodeString(ev, n, part)
                self._post(ev)
            time.sleep(0.001)

    def paste_text(self, text: str, restore_after_s: float = 0.45) -> None:
        """Clipboard paste with serialized save/restore (safe under rapid back-to-back pastes)."""
        from AppKit import NSPasteboardItem
        pb = NSPasteboard.generalPasteboard()
        with self._pb_lock:
            if self._pb_timer is not None:
                self._pb_timer.cancel()
                self._pb_timer = None
            if self._pb_saved is None:
                saved = []
                for item in pb.pasteboardItems() or []:
                    saved.append({str(t): item.dataForType_(t) for t in item.types()})
                self._pb_saved = saved
            self._pb_last_text = text
            pb.clearContents()
            pb.setString_forType_(text, NSPasteboardTypeString)
        self.hotkey("cmd", "v")

        def restore():
            with self._pb_lock:
                saved_items = self._pb_saved
                expected = self._pb_last_text
                self._pb_saved = None
                self._pb_last_text = None
                self._pb_timer = None
            if saved_items is None:
                return
            if pb.stringForType_(NSPasteboardTypeString) != expected:
                return  # user or app changed clipboard meanwhile; don't clobber
            pb.clearContents()
            items = []
            for d in saved_items:
                it = NSPasteboardItem.alloc().init()
                for t, data in d.items():
                    if data is not None:
                        it.setData_forType_(data, t)
                items.append(it)
            if items:
                pb.writeObjects_(items)

        with self._pb_lock:
            t = threading.Timer(restore_after_s, restore)
            t.daemon = True
            self._pb_timer = t
            t.start()
        time.sleep(0.015)

    def type_text(self, text: str, paste_threshold: int = 24) -> str:
        if len(text) > paste_threshold or "\n" in text:
            self.paste_text(text)
            return "paste"
        self.type_unicode(text)
        return "unicode"
