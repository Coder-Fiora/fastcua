"""macOS Accessibility (AX) tree: fast batched perception + direct control actions.

Uses AXUIElementCopyMultipleAttributeValues (1 Mach IPC per node instead of ~10) and
fetches AXActionNames lazily only on the matched target node.
"""
from __future__ import annotations

from collections import deque
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import ApplicationServices as AS

from .geometry import Rect

TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
ACTION_ROLES = {"AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
                "AXLink", "AXTab", "AXTabButton", "AXCell", "AXRow", "AXStaticText", "AXImage", "AXDisclosureTriangle",
                "AXMenuButton", "AXToolbarButton", "AXSegment"} | TEXT_ROLES

_BATCH_ATTRS = (
    "AXRole", "AXTitle", "AXDescription", "AXValue", "AXIdentifier",
    "AXPosition", "AXSize", "AXPlaceholderValue", "AXChildren",
)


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
    if v is None or _is_ax_error(v):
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


def focused_window(pid: int):
    return _attr(app_element(pid), "AXFocusedWindow")


def focused_element():
    sys_el = AS.AXUIElementCreateSystemWide()
    return _attr(sys_el, "AXFocusedUIElement")


def _node_and_children(el, depth: int) -> tuple[AXNode, Any]:
    err, vals = AS.AXUIElementCopyMultipleAttributeValues(el, _BATCH_ATTRS, 0, None)
    if err != 0 or not vals or len(vals) < len(_BATCH_ATTRS):
        return AXNode(el, _s(_attr(el, "AXRole")), _s(_attr(el, "AXTitle")),
                      _s(_attr(el, "AXDescription")), _s(_attr(el, "AXValue")),
                      _s(_attr(el, "AXIdentifier")), _point_size_from(_attr(el, "AXPosition"), _attr(el, "AXSize")),
                      depth, (), _s(_attr(el, "AXPlaceholderValue"))), _attr(el, "AXChildren")
    role, title, desc, value, ident, pos, size, ph, kids = vals
    if kids is None or _is_ax_error(kids) or isinstance(kids, (str, bytes)):
        kids = None
    return AXNode(
        element=el, role=_s(role), title=_s(title), desc=_s(desc),
        value=_s(value), ident=_s(ident), rect=_point_size_from(pos, size),
        depth=depth, actions=(), placeholder=_s(ph),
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


def snapshot(pid: int | None = None, *, include_menubar: bool = False, menubar_only: bool = False, **kw) -> list[AXNode]:
    pid = pid or frontmost_pid()
    if pid is None:
        return []
    app = app_element(pid)
    roots = []
    if not menubar_only:
        w = _attr(app, "AXFocusedWindow")
        if w is not None:
            roots.append(w)
    if include_menubar or menubar_only:
        mb = _attr(app, "AXMenuBar")
        if mb is not None:
            roots.append(mb)
    if not roots and not menubar_only:
        roots.append(app)
    out: list[AXNode] = []
    for r in roots:
        out.extend(walk(r, **kw))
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
    if best and role_hint and role_hint.lower() in node.role.lower():
        best = min(1.0, best + 0.1)
    return best


def find(label: str, nodes: list[AXNode], role_hint: str | None = None,
         visible: Rect | None = None) -> list[tuple[float, AXNode]]:
    scored = []
    for n in nodes:
        if visible is not None and (n.rect is None or n.rect.intersect(visible) is None):
            continue
        sc = match_score(n, label, role_hint)
        if sc > 0:
            scored.append((sc, n))
    scored.sort(key=lambda x: (
        -x[0],
        False if (visible is None or (x[1].rect and visible.contains(x[1].rect.cx, x[1].rect.cy))) else True,
        (x[1].rect.w * x[1].rect.h) if x[1].rect else 1e12,
    ))
    return scored


def find_by_signature(sig: dict, nodes: list[AXNode]) -> AXNode | None:
    for n in nodes:
        if n.role == sig.get("role") and n.rect and (
            (sig.get("ident") and n.ident == sig["ident"])
            or (sig.get("title") and n.title == sig["title"])
            or (sig.get("desc") and n.desc == sig["desc"])
        ):
            return n
    return None


# ---------------- direct control (no mouse needed) ----------------

def press(node_or_el) -> bool:
    el = getattr(node_or_el, "element", node_or_el)
    return AS.AXUIElementPerformAction(el, "AXPress") == 0


def set_value(node_or_el, text: str) -> bool:
    el = getattr(node_or_el, "element", node_or_el)
    return AS.AXUIElementSetAttributeValue(el, "AXValue", text) == 0


def focus(node_or_el) -> bool:
    el = getattr(node_or_el, "element", node_or_el)
    return AS.AXUIElementSetAttributeValue(el, "AXFocused", True) == 0


def summarize(nodes: list[AXNode], limit: int = 120, clip: Rect | None = None) -> str:
    """Compact text view of interactive elements for the planner prompt."""
    lines = []
    for n in nodes:
        if n.role not in ACTION_ROLES or not n.label or n.rect is None or n.rect.w < 2:
            continue
        if clip is not None and n.rect.intersect(clip) is None:
            continue
        lines.append(f"{n.role[2:]}:{n.label[:40]!r}")
        if len(lines) >= limit:
            break
    return "\n".join(lines)
