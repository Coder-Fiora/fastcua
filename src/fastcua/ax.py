"""macOS Accessibility (AX) tree: fast structured perception + direct control actions.

AX coordinates are global screen points (top-left origin) — same space as CGEvent.
Requires: System Settings → Privacy & Security → Accessibility (for the terminal / python).
"""
from __future__ import annotations

from collections import deque
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import ApplicationServices as AS
from AppKit import NSWorkspace

from .geometry import Rect

TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
ACTION_ROLES = {"AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
                "AXLink", "AXTab", "AXTabButton", "AXCell", "AXRow", "AXStaticText", "AXImage", "AXDisclosureTriangle",
                "AXMenuButton", "AXToolbarButton", "AXSegment"} | TEXT_ROLES


def is_trusted(prompt: bool = False) -> bool:
    if prompt:
        opts = {AS.kAXTrustedCheckOptionPrompt: True}
        return bool(AS.AXIsProcessTrustedWithOptions(opts))
    return bool(AS.AXIsProcessTrusted())


def _attr(el, name: str) -> Any:
    err, val = AS.AXUIElementCopyAttributeValue(el, name, None)
    return val if err == 0 else None


def _point_size(el) -> Rect | None:
    p, s = _attr(el, "AXPosition"), _attr(el, "AXSize")
    if p is None or s is None:
        return None
    ok1, pt = AS.AXValueGetValue(p, AS.kAXValueCGPointType, None)
    ok2, sz = AS.AXValueGetValue(s, AS.kAXValueCGSizeType, None)
    if not (ok1 and ok2):
        return None
    return Rect(float(pt.x), float(pt.y), float(sz.width), float(sz.height))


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


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (str, int, float)):
        return str(v)[:200]
    try:
        return str(v)[:200]
    except Exception:
        return ""


def frontmost_pid() -> int | None:
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return int(app.processIdentifier()) if app else None


def app_element(pid: int):
    el = AS.AXUIElementCreateApplication(pid)
    AS.AXUIElementSetMessagingTimeout(el, 0.25)  # never hang on a frozen app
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


def _node(el, depth: int) -> AXNode:
    err, acts = AS.AXUIElementCopyActionNames(el, None)
    return AXNode(
        element=el, role=_s(_attr(el, "AXRole")), title=_s(_attr(el, "AXTitle")),
        desc=_s(_attr(el, "AXDescription")), value=_s(_attr(el, "AXValue")),
        ident=_s(_attr(el, "AXIdentifier")), rect=_point_size(el), depth=depth,
        actions=tuple(acts or ()) if err == 0 else (),
        placeholder=_s(_attr(el, "AXPlaceholderValue")),
    )


def walk(root, max_nodes: int = 4000, time_budget_s: float = 0.35, clip: Rect | None = None) -> Iterator[AXNode]:
    """BFS over the AX tree with node + time budget (big trees can take seconds otherwise)."""
    t0 = time.monotonic()
    queue: deque[tuple[Any, int]] = deque([(root, 0)])
    n = 0
    while queue and n < max_nodes and time.monotonic() - t0 < time_budget_s:
        el, d = queue.popleft()
        node = _node(el, d)
        n += 1
        if clip is not None and node.rect is not None and node.rect.w > 0 and node.rect.intersect(clip) is None:
            continue  # off-screen subtree
        yield node
        kids = _attr(el, "AXChildren")
        if kids:
            queue.extend((k, d + 1) for k in kids)


def snapshot(pid: int | None = None, *, include_menubar: bool = False, **kw) -> list[AXNode]:
    pid = pid or frontmost_pid()
    if pid is None:
        return []
    app = app_element(pid)
    roots = []
    w = _attr(app, "AXFocusedWindow")
    if w is not None:
        roots.append(w)
    if include_menubar:
        mb = _attr(app, "AXMenuBar")
        if mb is not None:
            roots.append(mb)
    if not roots:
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


def find(label: str, nodes: list[AXNode], role_hint: str | None = None) -> list[tuple[float, AXNode]]:
    scored = [(match_score(n, label, role_hint), n) for n in nodes]
    scored = [x for x in scored if x[0] > 0]
    # prefer higher score, then smaller (more specific) element
    scored.sort(key=lambda x: (-x[0], (x[1].rect.w * x[1].rect.h) if x[1].rect else 1e12))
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


def summarize(nodes: list[AXNode], limit: int = 120) -> str:
    """Compact text view of interactive elements for the planner prompt."""
    lines = []
    for n in nodes:
        if n.role not in ACTION_ROLES or not n.label or n.rect is None or n.rect.w < 2:
            continue
        lines.append(f"{n.role[2:]}:{n.label[:40]!r}")
        if len(lines) >= limit:
            break
    return "\n".join(lines)
