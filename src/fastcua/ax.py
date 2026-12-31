"""macOS Accessibility (AX) tree: fast batched perception + direct control actions.

Uses AXUIElementCopyMultipleAttributeValues (1 Mach IPC per node instead of ~10) and
fetches AXActionNames lazily only on the matched target node.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import ctypes
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import ApplicationServices as AS

from .geometry import Rect


def _is_seq(v: Any) -> bool:
    return isinstance(v, Sequence) and not isinstance(v, (str, bytes))

TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
ACTION_ROLES = {"AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
                "AXLink", "AXTab", "AXTabButton", "AXCell", "AXRow", "AXStaticText", "AXImage", "AXDisclosureTriangle",
                "AXMenuButton", "AXToolbarButton", "AXSegment", "AXSlider", "AXValueIndicator", "AXIncrementor"} | TEXT_ROLES

_LEAF_ROLES = {"AXStaticText", "AXImage", "AXCheckBox", "AXRadioButton", "AXSlider",
               "AXIncrementor", "AXDisclosureTriangle", "AXValueIndicator"}
_VALUE_ROLES = TEXT_ROLES | {"AXStaticText", "AXCheckBox", "AXRadioButton",
                             "AXPopUpButton", "AXSlider", "AXValueIndicator"}
_VISIBLE_ROW_ROLES = {"AXTable", "AXOutline"}

_BATCH_ATTRS = (
    "AXRole", "AXTitle", "AXDescription", "AXIdentifier",
    "AXPosition", "AXSize", "AXPlaceholderValue", "AXEnabled", "AXVisibleChildren",
)

_ELECTRON_HINTS = (
    "chrome", "chromium", "electron", "vscode", "cursor", "slack", "lark", "feishu",
    "notion", "discord", "figma", "wechat", "xinwechat", "dingtalk", "arc",
    "brave", "edgemac", "obsidian", "spotify", "thebrowser", "todesktop",
)
_electron_lock = threading.Lock()
_electron_enabled_pids: set[int] = set()


class _NativeAXRef:
    """Lightweight handle pointing into the native C AXUIElement pool."""
    __slots__ = ("gen", "idx")

    def __init__(self, gen: int, idx: int):
        self.gen = gen
        self.idx = idx


def is_trusted(prompt: bool = False) -> bool:
    if prompt:
        opts = {AS.kAXTrustedCheckOptionPrompt: True}
        return bool(AS.AXIsProcessTrustedWithOptions(opts))
    return bool(AS.AXIsProcessTrusted())


def _is_ax_error(v) -> bool:
    return type(v).__name__ == "AXValueRef" and AS.AXValueGetType(v) == AS.kAXValueAXErrorType


def _attr(el, name: str) -> Any:
    err, val = AS.AXUIElementCopyAttributeValue(el, name, None)
    return val if err == 0 else None


def _point_size_from(p, s) -> Rect | None:
    if p is None or s is None or type(p).__name__ != "AXValueRef" or type(s).__name__ != "AXValueRef":
        return None
    ok1, pt = AS.AXValueGetValue(p, AS.kAXValueCGPointType, None)
    ok2, sz = AS.AXValueGetValue(s, AS.kAXValueCGSizeType, None)
    if not (ok1 and ok2):
        return None
    return Rect(float(pt.x), float(pt.y), float(sz.width), float(sz.height))


def _s(v) -> str:
    if v is None or isinstance(v, bool) or _is_ax_error(v):
        return ""
    if isinstance(v, (str, int, float)):
        return str(v)[:200]
    return ""


@dataclass
class AXNode:
    element: Any = field(repr=False)
    role: str
    title: str
    desc: str
    value: str
    ident: str
    rect: Rect | None
    depth: int
    actions: tuple[str, ...] = ()
    placeholder: str = ""
    enabled: bool = True

    @property
    def label(self) -> str:
        """Best human-visible label."""
        for s in (self.title, self.desc, self.placeholder, self.value if self.role not in TEXT_ROLES else "", self.ident):
            if s:
                return s
        return ""

    @property
    def is_text_input(self) -> bool:
        return self.role in TEXT_ROLES

    def signature(self) -> dict:
        return {"role": self.role, "title": self.title, "desc": self.desc, "ident": self.ident}


def actions_of(node: AXNode) -> tuple[str, ...]:
    """Fetch supported AX actions lazily (only needed for the single clicked element)."""
    if node.actions:
        return node.actions
    if isinstance(node.element, _NativeAXRef):
        from ._native import load_native
        lib = load_native()
        if lib is not None:
            buf = ctypes.create_string_buffer(2048)
            n = lib.fc_ax_copy_actions(node.element.gen, node.element.idx, buf, len(buf))
            if n > 0:
                node.actions = tuple(s for s in buf.value.decode("utf-8", "ignore").split("\n") if s)
        return node.actions
    err, acts = AS.AXUIElementCopyActionNames(node.element, None)
    if err == 0 and acts:
        node.actions = tuple(acts)
    return node.actions


def frontmost_pid() -> int | None:
    from .capture import frontmost_window
    _, info = frontmost_window()
    return info.get("pid")


def app_element(pid: int):
    el = AS.AXUIElementCreateApplication(pid)
    AS.AXUIElementSetMessagingTimeout(el, 0.2)
    return el


def enable_electron_ax(pid: int) -> None:
    """Chrome/Electron only expose a full tree after this hint (like --force-renderer-accessibility)."""
    el = app_element(pid)
    for attr in ("AXManualAccessibility", "AXEnhancedUserInterface"):
        try:
            AS.AXUIElementSetAttributeValue(el, attr, True)
        except Exception:
            pass


def maybe_enable_electron_ax(pid: int | None, bundle: str = "") -> None:
    """Enable AXManualAccessibility once per Chromium/Electron PID."""
    if not pid or not bundle:
        return
    low = bundle.lower()
    if not any(h in low for h in _ELECTRON_HINTS):
        return
    with _electron_lock:
        if pid in _electron_enabled_pids:
            return
        if len(_electron_enabled_pids) > 256:
            _electron_enabled_pids.clear()
        _electron_enabled_pids.add(pid)
    enable_electron_ax(pid)


def focused_window(pid: int):
    return _attr(app_element(pid), "AXFocusedWindow")


def focused_element():
    sys_el = AS.AXUIElementCreateSystemWide()
    return _attr(sys_el, "AXFocusedUIElement")


def focused_rect() -> tuple[Rect | None, str]:
    """Fast (~0.3ms) bounds and role of the currently focused UI element."""
    from ._native import load_native
    lib = load_native()
    if lib is not None:
        x, y, w, h = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rbuf = ctypes.create_string_buffer(64)
        if lib.fc_ax_focused_rect(ctypes.byref(x), ctypes.byref(y), ctypes.byref(w), ctypes.byref(h), rbuf, len(rbuf)) == 0:
            if w.value > 0 and h.value > 0:
                return Rect(x.value, y.value, w.value, h.value), rbuf.value.decode("utf-8", "ignore")
            return None, rbuf.value.decode("utf-8", "ignore")
    try:
        el = focused_element()
        if el is None:
            return None, ""
        err, vals = AS.AXUIElementCopyMultipleAttributeValues(el, ("AXRole", "AXPosition", "AXSize"), 0, None)
        if err == 0 and vals and len(vals) == 3:
            return _point_size_from(vals[1], vals[2]), _s(vals[0])
    except Exception:
        pass
    return None, ""


def _node_and_children(el, depth: int) -> tuple[AXNode, Any]:
    try:
        AS.AXUIElementSetMessagingTimeout(el, 0.15)
    except Exception:
        pass
    err, vals = AS.AXUIElementCopyMultipleAttributeValues(el, _BATCH_ATTRS, 0, None)
    if err != 0 or not vals or len(vals) < len(_BATCH_ATTRS):
        role = _s(_attr(el, "AXRole"))
        val = _s(_attr(el, "AXValue")) if role in _VALUE_ROLES else ""
        en_raw = _attr(el, "AXEnabled")
        enabled = True if en_raw is None else bool(en_raw)
        kids = None if role in _LEAF_ROLES else (_attr(el, "AXVisibleChildren") or _attr(el, "AXChildren"))
        return AXNode(el, role, _s(_attr(el, "AXTitle")),
                      _s(_attr(el, "AXDescription")), val,
                      _s(_attr(el, "AXIdentifier")), _point_size_from(_attr(el, "AXPosition"), _attr(el, "AXSize")),
                      depth, (), _s(_attr(el, "AXPlaceholderValue")), enabled=enabled), kids
    role_raw, title, desc, ident, pos, size, ph, en_raw, vkids = vals
    role = _s(role_raw)
    enabled = True if (en_raw is None or _is_ax_error(en_raw)) else bool(en_raw)
    val = _s(_attr(el, "AXValue")) if role in _VALUE_ROLES else ""
    kids = None
    if role not in _LEAF_ROLES:
        if vkids is not None and not _is_ax_error(vkids) and _is_seq(vkids) and len(vkids) > 0:
            kids = vkids
        else:
            if role in _VISIBLE_ROW_ROLES:
                vrows = _attr(el, "AXVisibleRows")
                if _is_seq(vrows) and len(vrows) > 0:
                    kids = vrows
            if kids is None:
                all_kids = _attr(el, "AXChildren")
                if _is_seq(all_kids):
                    kids = all_kids[:500]
    return AXNode(
        element=el, role=role, title=_s(title), desc=_s(desc),
        value=val, ident=_s(ident), rect=_point_size_from(pos, size),
        depth=depth, actions=(), placeholder=_s(ph), enabled=enabled,
    ), kids


def walk(root, max_nodes: int = 4000, time_budget_s: float = 0.25, clip: Rect | None = None) -> Iterator[AXNode]:
    """BFS over the AX tree with node + time budget."""
    t0 = time.monotonic()
    queue: deque[tuple[Any, int]] = deque([(root, 0)])
    n = 0
    while queue and n < max_nodes and time.monotonic() - t0 < time_budget_s:
        el, d = queue.popleft()
        node, kids = _node_and_children(el, d)
        n += 1
        if clip is not None and node.rect is not None and node.rect.w > 0 and node.rect.intersect(clip) is None:
            continue  # off-screen subtree
        yield node
        if kids:
            queue.extend((k, d + 1) for k in kids)


def _same_el(a, b) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


_ORIG_APP_ELEMENT = app_element
_ORIG_ATTR = _attr
_ORIG_WALK = walk


def _snapshot_native(
    pid: int,
    *,
    include_menubar: bool,
    menubar_only: bool,
    max_nodes: int,
    time_budget_s: float,
    clip: Rect | None,
) -> list[AXNode] | None:
    from ._native import load_native
    lib = load_native()
    if lib is None:
        return None
    has_clip = 1 if clip is not None else 0
    cx, cy, cw, ch = (clip.x, clip.y, clip.w, clip.h) if clip is not None else (0.0, 0.0, 0.0, 0.0)
    res_ptr = lib.fc_ax_snapshot(
        int(pid), 1 if include_menubar else 0, 1 if menubar_only else 0,
        int(max_nodes), float(time_budget_s) * 1000.0,
        has_clip, float(cx), float(cy), float(cw), float(ch),
    )
    if not res_ptr:
        return None
    try:
        res = res_ptr.contents
        cnt = int(res.count)
        if cnt <= 0:
            return []
        gen = int(res.gen)
        sbuf = ctypes.string_at(res.strings, res.strings_len) if (res.strings and res.strings_len > 0) else b""
        nodes_arr = res.nodes
        out: list[AXNode] = []
        for i in range(cnt):
            rec = nodes_arr[i]
            role = sbuf[rec.role_off:rec.role_off + rec.role_len].decode("utf-8", "ignore") if rec.role_len else ""
            title = sbuf[rec.title_off:rec.title_off + rec.title_len].decode("utf-8", "ignore") if rec.title_len else ""
            desc = sbuf[rec.desc_off:rec.desc_off + rec.desc_len].decode("utf-8", "ignore") if rec.desc_len else ""
            val = sbuf[rec.value_off:rec.value_off + rec.value_len].decode("utf-8", "ignore") if rec.value_len else ""
            ident = sbuf[rec.ident_off:rec.ident_off + rec.ident_len].decode("utf-8", "ignore") if rec.ident_len else ""
            ph = sbuf[rec.ph_off:rec.ph_off + rec.ph_len].decode("utf-8", "ignore") if rec.ph_len else ""
            rect = Rect(rec.x, rec.y, rec.w, rec.h) if rec.has_rect else None
            out.append(AXNode(
                element=_NativeAXRef(gen, rec.idx),
                role=role, title=title, desc=desc, value=val, ident=ident,
                rect=rect, depth=rec.depth, actions=(), placeholder=ph, enabled=bool(rec.enabled),
            ))
        return out
    finally:
        lib.fc_ax_snapshot_free(res_ptr)


def snapshot(pid: int | None = None, *, include_menubar: bool = False, menubar_only: bool = False,
             bundle: str = "", use_native: bool = True, **kw) -> list[AXNode]:
    pid = pid or frontmost_pid()
    if pid is None:
        return []
    maybe_enable_electron_ax(pid, bundle)
    max_nodes = int(kw.pop("max_nodes", 4000))
    budget_s = float(kw.pop("time_budget_s", 0.25))
    clip = kw.get("clip")

    # Use native C/ObjC BFS unless disabled or hooks are monkeypatched (e.g. unit tests)
    unpatched = (app_element is _ORIG_APP_ELEMENT and _attr is _ORIG_ATTR and walk is _ORIG_WALK)
    if use_native and unpatched:
        native_nodes = _snapshot_native(
            pid, include_menubar=include_menubar, menubar_only=menubar_only,
            max_nodes=max_nodes, time_budget_s=budget_s, clip=clip,
        )
        if native_nodes is not None:
            return native_nodes

    app = app_element(pid)
    roots = []

    def add_root(el):
        if el is not None and not _is_ax_error(el) and not any(_same_el(el, r) for r in roots):
            roots.append(el)

    focused_w = top_children = wins = menubar = None
    if unpatched:
        err, vals = AS.AXUIElementCopyMultipleAttributeValues(
            app, ("AXFocusedWindow", "AXChildren", "AXWindows", "AXMenuBar"), 0, None
        )
        if err == 0 and vals and len(vals) == 4:
            focused_w, top_children, wins, menubar = vals
        else:
            focused_w = _attr(app, "AXFocusedWindow")
            top_children = _attr(app, "AXChildren")
            wins = _attr(app, "AXWindows")
            menubar = _attr(app, "AXMenuBar")
    else:
        if not menubar_only:
            focused_w = _attr(app, "AXFocusedWindow")
            top_children = _attr(app, "AXChildren")
            wins = _attr(app, "AXWindows")
        if include_menubar or menubar_only:
            menubar = _attr(app, "AXMenuBar")

    if not menubar_only:
        add_root(focused_w)
        # Include open popup/context menus, sheets, popovers, or floating panels attached to the app.
        if _is_seq(top_children):
            for c in top_children:
                r = _s(_attr(c, "AXRole"))
                if r in ("AXMenu", "AXPopover", "AXSheet"):
                    add_root(c)
                elif r == "AXWindow" and _s(_attr(c, "AXSubrole")) in ("AXFloatingWindow", "AXDialog", "AXSheet", "AXSystemDialog"):
                    add_root(c)
        if _is_seq(wins):
            for w in wins[:4]:
                if _s(_attr(w, "AXSubrole")) in ("AXFloatingWindow", "AXDialog", "AXSheet"):
                    add_root(w)
    if include_menubar or menubar_only:
        add_root(menubar)
    if not roots and not menubar_only:
        roots.append(app)

    t0 = time.monotonic()
    out: list[AXNode] = []
    for r in roots:
        rem_nodes = max_nodes - len(out)
        rem_s = budget_s - (time.monotonic() - t0)
        if rem_nodes <= 0 or rem_s <= 0:
            break
        out.extend(walk(r, max_nodes=rem_nodes, time_budget_s=rem_s, **kw))
    return out


def _norm(s: str) -> str:
    return "".join(s.lower().split())


def match_score(node: AXNode, label: str, role_hint: str | None = None) -> float:
    if not label or node.rect is None or node.rect.w <= 1 or node.rect.h <= 1:
        return 0.0
    q = _norm(label)
    best = 0.0
    for s, weight in ((node.title, 1.0), (node.desc, 0.95), (node.placeholder, 0.9), (node.ident, 0.8), (node.value, 0.75)):
        if not s:
            continue
        t = _norm(s)
        if t == q:
            sc = 1.0
        elif t.startswith(q) or t.endswith(q):
            sc = 0.85 * min(1.0, len(q) / max(1, len(t)) + 0.3)
        elif q in t:
            sc = 0.7 * min(1.0, len(q) / max(1, len(t)) + 0.3)
        else:
            continue
        best = max(best, sc * weight)
    if best and node.role in ACTION_ROLES:
        best = min(1.0, best + 0.05)
    if best and role_hint:
        rl, rh = node.role.lower(), role_hint.strip().lower()
        if rh:
            if rl == rh or rl == f"ax{rh}":
                best = min(1.0, best + 0.12)
            elif rh in rl:
                best = min(1.0, best + 0.06)
    if best and not node.enabled:
        best *= 0.45
    return best


def find(label: str, nodes: list[AXNode], role_hint: str | None = None,
         visible: Rect | None = None, *, near: tuple[float, float] | None = None) -> list[tuple[float, AXNode]]:
    scored = []
    for n in nodes:
        if visible is not None and (n.rect is None or n.rect.intersect(visible) is None):
            continue
        sc = match_score(n, label, role_hint)
        if sc > 0:
            scored.append((sc, n))
    if near is not None:
        nx, ny = near
        scored.sort(key=lambda x: (
            -round(x[0], 1),
            not x[1].enabled,
            False if (visible is None or (x[1].rect and visible.contains(x[1].rect.cx, x[1].rect.cy))) else True,
            ((x[1].rect.cx - nx) ** 2 + (x[1].rect.cy - ny) ** 2) if x[1].rect else 1e12,
            (x[1].rect.w * x[1].rect.h) if x[1].rect else 1e12,
        ))
    else:
        scored.sort(key=lambda x: (
            -x[0],
            not x[1].enabled,
            False if (visible is None or (x[1].rect and visible.contains(x[1].rect.cx, x[1].rect.cy))) else True,
            (x[1].rect.w * x[1].rect.h) if x[1].rect else 1e12,
        ))
    return scored


def find_by_signature(sig: dict, nodes: list[AXNode], *, visible: Rect | None = None,
                      near: tuple[float, float] | None = None) -> AXNode | None:
    cands: list[AXNode] = []
    for n in nodes:
        if not n.enabled or not n.rect:
            continue
        if visible is not None and n.rect.intersect(visible) is None:
            continue
        if n.role == sig.get("role") and (
            (sig.get("ident") and n.ident == sig["ident"])
            or (sig.get("title") and n.title == sig["title"])
            or (sig.get("desc") and n.desc == sig["desc"])
        ):
            cands.append(n)
    if not cands:
        return None
    if near is not None and len(cands) > 1:
        nx, ny = near
        cands.sort(key=lambda n: (n.rect.cx - nx) ** 2 + (n.rect.cy - ny) ** 2)
    return cands[0]


# ---------------- direct control (no mouse needed) ----------------

def press(node_or_el) -> bool:
    el = getattr(node_or_el, "element", node_or_el)
    if isinstance(el, _NativeAXRef):
        from ._native import load_native
        lib = load_native()
        return bool(lib and lib.fc_ax_perform_action(el.gen, el.idx, b"AXPress") == 0)
    return AS.AXUIElementPerformAction(el, "AXPress") == 0


def set_value(node_or_el, text: str) -> bool:
    el = getattr(node_or_el, "element", node_or_el)
    if isinstance(el, _NativeAXRef):
        from ._native import load_native
        lib = load_native()
        return bool(lib and lib.fc_ax_set_value(el.gen, el.idx, text.encode("utf-8")) == 0)
    return AS.AXUIElementSetAttributeValue(el, "AXValue", text) == 0


def get_value_str(node_or_el) -> str | None:
    el = getattr(node_or_el, "element", node_or_el)
    if isinstance(el, _NativeAXRef):
        from ._native import load_native
        lib = load_native()
        if lib is None:
            return None
        buf = ctypes.create_string_buffer(4096)
        if lib.fc_ax_get_value_str(el.gen, el.idx, buf, len(buf)) == 0:
            return buf.value.decode("utf-8", "ignore")
        return None
    v = _attr(el, "AXValue")
    return str(v) if isinstance(v, (str, int, float)) and not isinstance(v, bool) else None


def focus(node_or_el) -> bool:
    el = getattr(node_or_el, "element", node_or_el)
    if isinstance(el, _NativeAXRef):
        from ._native import load_native
        lib = load_native()
        return bool(lib and lib.fc_ax_focus(el.gen, el.idx) == 0)
    return AS.AXUIElementSetAttributeValue(el, "AXFocused", True) == 0


def press_menu_shortcut(pid: int, keys: Sequence[str], *, time_budget_s: float = 0.35) -> bool:
    """Trigger a Cmd-based menu shortcut (e.g. cmd+a, cmd+s) directly via AXMenuBar without foreground focus."""
    if not pid or not keys:
        return False
    cleaned = [str(k).strip().lower() for k in keys if str(k).strip()]
    if not cleaned:
        return False
    has_cmd = False
    want_mods = 0
    main_keys: list[str] = []
    for k in cleaned:
        if k in ("cmd", "command", "meta"):
            has_cmd = True
        elif k == "shift":
            want_mods |= 1
        elif k in ("opt", "option", "alt"):
            want_mods |= 2
        elif k in ("ctrl", "control"):
            want_mods |= 4
        else:
            main_keys.append(k)
    if not has_cmd or len(main_keys) != 1 or len(main_keys[0]) != 1:
        return False
    target_char = main_keys[0].upper()
    try:
        app = app_element(int(pid))
        menubar = _attr(app, "AXMenuBar")
        if menubar is None or _is_ax_error(menubar):
            return False
        t0 = time.monotonic()
        queue: deque[tuple[Any, int]] = deque([(menubar, 0)])
        visited = 0
        while queue and visited < 600 and (time.monotonic() - t0) < time_budget_s:
            el, depth = queue.popleft()
            visited += 1
            try:
                AS.AXUIElementSetMessagingTimeout(el, 0.15)
            except Exception:
                pass
            cmd_char = _s(_attr(el, "AXMenuItemCmdChar")).upper()
            if cmd_char == target_char:
                mods_raw = _attr(el, "AXMenuItemCmdModifiers")
                mods = 0 if (mods_raw is None or _is_ax_error(mods_raw)) else int(mods_raw)
                en_raw = _attr(el, "AXEnabled")
                enabled = True if (en_raw is None or _is_ax_error(en_raw)) else bool(en_raw)
                if enabled and (mods & 0x0F) == want_mods:
                    return AS.AXUIElementPerformAction(el, "AXPress") == 0
            if depth < 4:
                kids = _attr(el, "AXChildren")
                if _is_seq(kids):
                    for child in kids[:120]:
                        queue.append((child, depth + 1))
    except Exception:
        return False
    return False


_INTERNAL_IMG_MARKERS = ("ImageView", "ShadowView", "_shadowImageView")


def _is_decorative_image(n: AXNode) -> bool:
    return n.role == "AXImage" and not (n.title or n.desc or n.value) and (
        not n.ident or any(m in n.ident for m in _INTERNAL_IMG_MARKERS) or n.ident.startswith("_")
    )


def summarize(nodes: list[AXNode], limit: int = 120, clip: Rect | None = None) -> str:
    """Compact text view of labeled interactive elements (interactive controls prioritized over StaticText)."""
    interactive: list[str] = []
    texts: list[str] = []
    seen_text: set[str] = set()
    for n in nodes:
        if n.role not in ACTION_ROLES or not n.label or n.rect is None or n.rect.w < 2:
            continue
        if not n.enabled:
            continue
        if _is_decorative_image(n):
            continue
        if clip is not None and n.rect.intersect(clip) is None:
            continue
        line = f"{n.role[2:]}:{n.label[:40]!r}"
        if n.role == "AXStaticText":
            if line not in seen_text:
                seen_text.add(line)
                texts.append(line)
        else:
            interactive.append(line)
    if len(interactive) >= limit:
        return "\n".join(interactive[:limit])
    rem = limit - len(interactive)
    return "\n".join(interactive + texts[:rem])


# Eagerly resolve PyObjC lazy symbols at import time to prevent multi-thread ObjCLazyModule races.
for _ax_sym in (
    "AXIsProcessTrusted", "AXIsProcessTrustedWithOptions", "kAXTrustedCheckOptionPrompt",
    "AXValueGetType", "kAXValueAXErrorType", "AXValueGetValue", "kAXValueCGPointType", "kAXValueCGSizeType",
    "AXUIElementCopyAttributeValue", "AXUIElementCopyActionNames", "AXUIElementCreateApplication",
    "AXUIElementSetMessagingTimeout", "AXUIElementSetAttributeValue", "AXUIElementCreateSystemWide",
    "AXUIElementCopyMultipleAttributeValues", "AXUIElementPerformAction",
):
    getattr(AS, _ax_sym)


_SOM_SKIP_ROLES = {"AXStaticText", "AXRow"}


def som_candidates(
    nodes: list[AXNode],
    clip: Rect | None = None,
    *,
    include_labeled: bool = False,
    limit: int = 40,
) -> list[AXNode]:
    """Extract deterministic reading-order clickable AX controls for Set-of-Mark (#N).

    By default returns *unlabeled* interactive controls dropped by `summarize()` so icon-only
    buttons remain directly addressable via `som` without guessing coordinates.
    """
    clip_area = (clip.w * clip.h) if clip else 0.0
    raw: list[AXNode] = []
    for n in nodes:
        if n.role not in ACTION_ROLES or n.role in _SOM_SKIP_ROLES or _is_decorative_image(n):
            continue
        if not include_labeled and n.label:
            continue
        r = n.rect
        if r is None or r.w < 10 or r.h < 10:
            continue
        if max(r.w, r.h) / max(1.0, min(r.w, r.h)) > 12.0:
            continue
        if clip is not None:
            inter = r.intersect(clip)
            if inter is None or inter.w < 4 or inter.h < 4:
                continue
            if clip_area > 0 and (r.w * r.h) > 0.40 * clip_area:
                continue
        elif r.w > 900 or r.h > 500:
            continue
        raw.append(n)

    # Reading-order sort via row clustering so minor y jitter never flips IDs across fixed bucket edges.
    raw.sort(key=lambda n: (n.rect.y, n.rect.x, n.role, -n.depth))
    rows: list[list[AXNode]] = []
    row_y = -1e9
    for n in raw:
        if not rows or abs(n.rect.y - row_y) > 8.0:
            rows.append([n])
            row_y = n.rect.y
        else:
            rows[-1].append(n)
    ordered: list[AXNode] = []
    for row in rows:
        row.sort(key=lambda n: (n.rect.x, n.role, -n.depth))
        ordered.extend(row)

    kept: list[AXNode] = []
    for n in ordered:
        r = n.rect
        dup = False
        for i, prev in enumerate(kept):
            pr = prev.rect
            if abs(r.cx - pr.cx) <= 5.0 and abs(r.cy - pr.cy) <= 5.0 and abs(r.w - pr.w) <= 10.0 and abs(r.h - pr.h) <= 10.0:
                dup = True
                # Prefer deeper or non-image interactive control over outer wrapper
                if (prev.role == "AXImage" and n.role != "AXImage") or n.depth > prev.depth:
                    kept[i] = n
                break
        if not dup:
            kept.append(n)
            if len(kept) >= limit:
                break
    return kept


def format_som(nodes: list[AXNode], bounds: Rect) -> str:
    """Format Set-of-Mark candidates as '[#i] Role @(rx,ry) wxhpt [label]' lines."""
    lines = []
    bw = max(1.0, bounds.w)
    bh = max(1.0, bounds.h)
    for i, n in enumerate(nodes, 1):
        r = n.rect
        rx = max(0.0, min(1.0, (r.cx - bounds.x) / bw))
        ry = max(0.0, min(1.0, (r.cy - bounds.y) / bh))
        tag = f" {n.label[:24]!r}" if n.label else ""
        lines.append(f"[#{i}] {n.role[2:]}{tag} @({rx:.3f},{ry:.3f}) {r.w:.0f}x{r.h:.0f}pt")
    return "\n".join(lines)
