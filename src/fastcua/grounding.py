"""L1 grounding: AX-first (10-40ms), then smart Fast/Accurate OCR + hedged local VLM.

Perception results (AX snapshot, OCR) are cached per frame; AX can be prefetched in the
background right after the screen settles.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from . import ax, ocr, vlm
from .capture import ScreenLockedError, capture, capture_active_window, frontmost_window
from .config import Config
from .geometry import Frame, Rect, parse_roi
from .plan import Step

_perc_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="perc")
_ocr_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ocr")
_vlm_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="vlm")
_pool = _perc_pool  # backwards compatibility for warmup / tests
_ORIG_CAPTURE_ACTIVE_WINDOW = capture_active_window


@dataclass
class Hit:
    x: float
    y: float
    source: str                  # anchor-ax | anchor-ocr | anchor-tpl | ax | ocr | vlm
    conf: float
    rect: Rect | None = None
    node: ax.AXNode | None = None
    ms: float = 0.0
    detail: str = ""


class Perception:
    """One observation of the active window, with lazily/prefetched AX + OCR and optional lazy frame capture."""

    def __init__(
        self,
        cfg: Config,
        frame: Frame | None = None,
        info: dict | None = None,
        *,
        capture_frame: bool = True,
        capture_fn=None,
        ax_fn=None,
        text_fn=None,
    ):
        self.cfg = cfg
        self.created_at = time.monotonic()
        self._frame: Frame | None = frame
        self._capture_fn = capture_fn
        self._ax_fn = ax_fn
        self._text_fn = text_fn
        self._page_text: str | None = None
        if frame is None:
            if capture_fn is not None:
                self._frame, info = capture_fn()
                info = dict(info or {})
            elif capture_frame or capture_active_window is not _ORIG_CAPTURE_ACTIVE_WINDOW:
                self._frame, info = capture_active_window()
            else:
                rect, info = frontmost_window()
                info = dict(info or {})
                if info.get("locked"):
                    raise ScreenLockedError("macOS screen is locked (CGSSessionScreenIsLocked); unlock display first")
                if rect is not None:
                    info["window_rect"] = rect
        self.info = info or {}
        self._ax: Future | None = None
        self._ocr_fast: Future | None = None
        self._ocr_acc: Future | None = None
        self._som_unlabeled: list[ax.AXNode] | None = None
        self._som_all: list[ax.AXNode] | None = None
        self.timings: dict[str, float] = {}

    @property
    def has_custom_ax(self) -> bool:
        return self._ax_fn is not None

    @property
    def has_frame(self) -> bool:
        return self._frame is not None

    @property
    def frame(self) -> Frame:
        if self._frame is None:
            if self._capture_fn is not None:
                self._frame, info = self._capture_fn()
                if info:
                    self.info.update(info)
                return self._frame
            wr = self.info.get("window_rect")
            if isinstance(wr, Rect):
                self._frame = capture(wr)
            else:
                self._frame, info = capture_active_window()
                if info:
                    self.info.update(info)
        return self._frame

    @frame.setter
    def frame(self, value: Frame) -> None:
        self._frame = value

    @property
    def screen_rect(self) -> Rect:
        if self._frame is not None:
            return self._frame.screen_rect
        wr = self.info.get("window_rect")
        if isinstance(wr, Rect):
            return wr
        return self.frame.screen_rect

    def prefetch(self, ax_on: bool = True, ocr_on: bool = False) -> "Perception":
        if ax_on:
            self.ax_future()
        if ocr_on:
            self.ocr_future()
        return self

    def ax_future(self) -> Future:
        if self._ax is None:
            def run():
                t = time.monotonic()
                if self._ax_fn is not None:
                    nodes = self._ax_fn()
                else:
                    if not ax.is_trusted():
                        return []
                    pid = self.info.get("pid") or ax.frontmost_pid()
                    nodes = ax.snapshot(
                        pid,
                        include_menubar=False,
                        bundle=self.info.get("bundle", ""),
                        use_native=self.cfg.use_native,
                        max_nodes=self.cfg.ax_max_nodes,
                        time_budget_s=self.cfg.ax_time_budget_s,
                    )
                self.timings["ax_ms"] = (time.monotonic() - t) * 1000
                return nodes
            self._ax = _perc_pool.submit(run)
        return self._ax

    def ocr_future(self, accurate: bool | None = None) -> Future:
        acc = self.cfg.ocr_accurate if accurate is None else accurate
        slot = "_ocr_acc" if acc else "_ocr_fast"
        fut = getattr(self, slot)
        if fut is None:
            langs = self.cfg.ocr_languages if acc else ("en-US",)
            fr = self.frame
            def run():
                t = time.monotonic()
                lines = ocr.recognize(fr, langs, acc)
                self.timings["ocr_ms"] = (time.monotonic() - t) * 1000
                return lines
            fut = _ocr_pool.submit(run)
            setattr(self, slot, fut)
        return fut

    def ax_nodes(self, timeout: float | None = 2.0) -> list[ax.AXNode]:
        try:
            return self.ax_future().result(timeout)
        except Exception:
            return []

    def ocr_lines(self, timeout: float | None = 5.0, accurate: bool | None = None) -> list[ocr.OCRLine]:
        try:
            return self.ocr_future(accurate=accurate).result(timeout)
        except Exception:
            return []

    def has_text(self, text: str, *, allow_ocr: bool = True) -> bool:
        q = "".join(text.lower().split())
        if not q:
            return False
        title = self.info.get("window_title", "")
        if title and q in "".join(title.lower().split()):
            return True
        url = self.info.get("url", "")
        if url and q in "".join(url.lower().split()):
            return True
        for n in self.ax_nodes():
            for s in (n.title, n.desc, n.placeholder, n.value):
                if s and q in "".join(s.lower().split()):
                    return True
        if self._text_fn is not None:
            if self._page_text is None:
                try:
                    self._page_text = self._text_fn() or ""
                except Exception:
                    self._page_text = ""
            if self._page_text and q in "".join(self._page_text.lower().split()):
                return True
        if not allow_ocr:
            return False
        need_acc = self.cfg.ocr_accurate or not text.isascii()
        return ocr.contains_text(self.ocr_lines(accurate=need_acc), text)

    def som_nodes(self, *, include_labeled: bool = False, limit: int = 40) -> list[ax.AXNode]:
        slot = "_som_all" if include_labeled else "_som_unlabeled"
        cached = getattr(self, slot)
        if cached is None:
            cached = ax.som_candidates(
                self.ax_nodes(), clip=self.screen_rect, include_labeled=include_labeled, limit=limit,
            ) if (self.has_custom_ax or ax.is_trusted()) else []
            setattr(self, slot, cached)
        self._last_som_include_labeled = include_labeled
        return cached


_SOM_RE = re.compile(r"^#(\d+)$")
_SNAP_SKIP_ROLES = {"AXStaticText", "AXGroup", "AXScrollArea", "AXWindow", "AXWebArea", "AXSplitGroup", "AXLayoutArea"}


def _som_ref(step: Step) -> int | None:
    if step.som is not None and int(step.som) >= 1:
        return int(step.som)
    for txt in (step.label, step.target):
        if txt:
            m = _SOM_RE.match(txt.strip())
            if m:
                return int(m.group(1))
    return None


def _snap_to_ax(x: float, y: float, nodes: list[ax.AXNode], vis: Rect, max_dist: float = 22.0) -> ax.AXNode | None:
    """Snap a VLM hit point onto the tightest containing or nearby enabled interactive AX control."""
    best: ax.AXNode | None = None
    best_key: tuple[int, float, float] | None = None
    vis_area = max(1.0, vis.w * vis.h)
    for n in nodes:
        if not n.enabled or n.role not in ax.ACTION_ROLES or n.role in _SNAP_SKIP_ROLES:
            continue
        r = n.rect
        if r is None or r.w < 8 or r.h < 8 or (r.w * r.h) > 0.25 * vis_area:
            continue
        if r.intersect(vis) is None:
            continue
        inside = r.contains(x, y)
        dx = max(0.0, r.x - x, x - (r.x + r.w))
        dy = max(0.0, r.y - y, y - (r.y + r.h))
        edge_d = (dx * dx + dy * dy) ** 0.5
        if not inside and edge_d > max_dist:
            continue
        key = (0 if inside else 1, edge_d, r.w * r.h)
        if best_key is None or key < best_key:
            best_key = key
            best = n
    return best


class Grounder:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _resolve_near(self, near_text: str | None, p: Perception) -> tuple[float, float] | None:
        if not near_text:
            return None
        vis = p.screen_rect
        if p.has_custom_ax or ax.is_trusted():
            res = ax.find(near_text, p.ax_nodes(), visible=vis)
            if res and res[0][1].rect is not None:
                return res[0][1].rect.center
        need_acc = self.cfg.ocr_accurate or not near_text.isascii()
        ores = ocr.find(near_text, p.ocr_lines(accurate=need_acc), p.frame)
        if ores:
            return ores[0][1].center
        return None

    def _som_locate(self, idx: int, p: Perception) -> Hit | None:
        inc_labeled = bool(getattr(p, "_last_som_include_labeled", False))
        cands = p.som_nodes(include_labeled=inc_labeled)
        if 1 <= idx <= len(cands):
            n = cands[idx - 1]
            vis = p.screen_rect
            if n.rect is not None:
                if vis.contains(n.rect.cx, n.rect.cy):
                    x, y = n.rect.center
                else:
                    inter = n.rect.intersect(vis)
                    x, y = inter.center if inter is not None else n.rect.center
                return Hit(x, y, "som-ax", 0.96, n.rect, n, detail=f"#{idx}:{n.role[2:]}")
        return None

    def _ax_locate(self, step: Step, p: Perception, roi: Rect | None = None,
                   near_pt: tuple[float, float] | None = None) -> Hit | None:
        if not step.label or (not p.has_custom_ax and not ax.is_trusted()):
            return None
        vis = roi or p.screen_rect
        nodes = p.ax_nodes()
        res = ax.find(step.label, nodes, step.role, visible=vis, near=near_pt)
        if not res and roi is None and not p.has_custom_ax:
            # Open context/popup menus may sit slightly outside the main window rect.
            menu_nodes = [n for n in nodes if n.role == "AXMenuItem"]
            if menu_nodes:
                res = ax.find(step.label, menu_nodes, step.role, near=near_pt)
        if not res and roi is None and step.role == "menuitem" and not p.has_custom_ax:
            pid = p.info.get("pid") or ax.frontmost_pid()
            res = ax.find(
                step.label,
                ax.snapshot(pid, menubar_only=True, use_native=self.cfg.use_native, time_budget_s=0.15),
                step.role,
                near=near_pt,
            )
        if not res:
            return None
        pick = max(0, int(step.index) - 1) if step.index is not None else 0
        if pick >= len(res):
            return None
        sc, n = res[pick]
        if vis.contains(n.rect.cx, n.rect.cy):
            x, y = n.rect.center
        else:
            inter = n.rect.intersect(vis)
            x, y = inter.center if inter is not None else n.rect.center
        return Hit(x, y, "ax", sc, n.rect, n, detail=f"{n.role}:{n.label}")

    def _ocr_locate(self, step: Step, p: Perception, accurate: bool, roi: Rect | None = None,
                    near_pt: tuple[float, float] | None = None) -> Hit | None:
        if not step.label:
            return None
        if roi is not None:
            langs = self.cfg.ocr_languages if accurate else ("en-US",)
            lines = ocr.recognize(p.frame, langs, accurate=accurate, roi=roi)
            res = ocr.find(step.label, lines, p.frame, near=near_pt)
        else:
            res = ocr.find(step.label, p.ocr_lines(accurate=accurate), p.frame, near=near_pt)
        if not res:
            return None
        pick = max(0, int(step.index) - 1) if step.index is not None else 0
        if pick >= len(res):
            return None
        sc, r, text = res[pick]
        # When an explicit AX role is requested (e.g. button/textfield), cap OCR score below
        # immediate short-circuit threshold (0.85) so AX gets a chance to beat plain text hits.
        if step.role and (p.has_custom_ax or ax.is_trusted()):
            sc = min(sc, 0.82)
        return Hit(r.cx, r.cy, "ocr", sc, r, detail=text)

    def _vlm_locate(self, step: Step, p: Perception, roi: Rect | None = None) -> Hit | None:
        desc = step.target or step.label
        if not (desc and self.cfg.grounder.enabled):
            return None
        if step.label and step.target and step.label not in step.target:
            desc = f'{step.target} (text: "{step.label}")'
        work = p.frame
        if roi is not None:
            try:
                work = p.frame.crop_screen(roi)
            except ValueError:
                work = p.frame
        ax_list: list[ax.AXNode] | None = None
        if (p.has_custom_ax or ax.is_trusted()) and (p.has_custom_ax or p._ax is not None or p.info.get("pid")):
            ax_list = p.ax_nodes()
        res = vlm.ground_with_zoom(
            self.cfg.grounder,
            work,
            desc,
            max_side=self.cfg.grounder_max_side,
            coord_mode=self.cfg.grounder_coord_mode,
            family=self.cfg.grounder_family,
            zoom_crop=(self.cfg.vlm_zoom_crop and roi is None),
            ax_nodes=ax_list,
        )
        if res is None:
            return None
        hx, hy = res.x, res.y
        snapped: ax.AXNode | None = None
        if ax_list:
            snapped = _snap_to_ax(hx, hy, ax_list, roi or p.screen_rect)
            if snapped is not None and snapped.rect is not None:
                hx, hy = snapped.rect.center
        src = "vlm-ax" if snapped is not None else ("vlm-zoom" if res.zoomed else "vlm")
        return Hit(hx, hy, src, res.conf, snapped.rect if snapped else None, snapped, detail=desc)

    def locate(self, step: Step, p: Perception) -> Hit | None:
        """AX-lead + smart OCR (isolated pool, ROI-cropped) + hedged local VLM:
        - Explicit xy / rel / SoM #N: resolve immediately in <= 1ms without triggering frame capture.
        - Native apps: AX gets a short lead window (default 25ms) so 400ms Accurate OCR is never
          launched needlessly when AX already hits.
        - Web/Electron/self-drawn UIs: falls into isolated OCR pool (ROI-cropped if roi set) + hedged VLM.
        - VLM hits snap onto nearby enabled AX controls when available.
        """
        t0 = time.monotonic()
        if step.xy and len(step.xy) >= 2:
            return Hit(float(step.xy[0]), float(step.xy[1]), "xy", 1.0, detail="explicit-xy")
        if step.rel and len(step.rel) >= 2:
            sr = p.screen_rect
            return Hit(sr.x + float(step.rel[0]) * sr.w, sr.y + float(step.rel[1]) * sr.h,
                       "rel", 1.0, detail=f"rel({step.rel[0]:.3f},{step.rel[1]:.3f})")
        som_idx = _som_ref(step)
        if som_idx is not None:
            h = self._som_locate(som_idx, p)
            if h is not None:
                h.ms = (time.monotonic() - t0) * 1000
                return h

        sr = p.screen_rect
        roi = parse_roi(step.roi, sr) if step.roi else None
        near_pt = self._resolve_near(step.near, p) if step.near else None
        text_label = None if (som_idx is not None and step.label and _SOM_RE.match(step.label.strip())) else step.label
        futs: dict[Future, str] = {}
        pending: set[Future] = set()
        hits: list[Hit] = []
        need_acc = bool(text_label and (self.cfg.ocr_accurate or not text_label.isascii()))
        ax_trusted = p.has_custom_ax or ax.is_trusted()
        ocr_started = False

        def start_ocr():
            nonlocal ocr_started
            if not ocr_started and text_label:
                ocr_started = True
                f = _ocr_pool.submit(self._ocr_locate, step, p, need_acc, roi, near_pt)
                futs[f] = "ocr"
                pending.add(f)

        if text_label:
            if ax_trusted:
                f_ax = _perc_pool.submit(self._ax_locate, step, p, roi, near_pt)
                futs[f_ax] = "ax"
                pending.add(f_ax)
                # Give AX a brief head start before burning CPU/ANE on Vision OCR
                lead_s = max(0.0, self.cfg.ax_lead_ms / 1000.0)
                if lead_s > 0:
                    done_ax, _ = wait({f_ax}, timeout=lead_s)
                    if done_ax:
                        pending.discard(f_ax)
                        try:
                            h = f_ax.result()
                        except Exception as e:
                            h = None
                            print(f"[grounding] ax error: {e}")
                        if h:
                            h.ms = (time.monotonic() - t0) * 1000
                            hits.append(h)
                            if h.conf >= 0.85:
                                return h
                start_ocr()
            else:
                start_ocr()

        vlm_started = False
        hedge_ms = max(self.cfg.vlm_hedge_ms, self.cfg.vlm_cjk_hedge_ms) if need_acc else self.cfg.vlm_hedge_ms
        hedge_deadline = t0 + hedge_ms / 1000

        def start_vlm():
            nonlocal vlm_started
            vlm_desc = step.target or text_label
            if not vlm_started and self.cfg.grounder.enabled and vlm_desc:
                vlm_started = True
                f = _vlm_pool.submit(self._vlm_locate, step, p, roi)
                futs[f] = "vlm"
                pending.add(f)

        if not text_label:
            start_vlm()
        while pending:
            timeout = None if vlm_started else max(0.0, hedge_deadline - time.monotonic())
            done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for f in done:
                pending.discard(f)
                try:
                    h = f.result()
                except Exception as e:
                    h = None
                    print(f"[grounding] {futs[f]} error: {e}")
                if h:
                    h.ms = (time.monotonic() - t0) * 1000
                    hits.append(h)
            best = max(hits, key=lambda h: h.conf, default=None)
            if best and best.conf >= 0.85:
                return best
            if not vlm_started and (time.monotonic() >= hedge_deadline or not pending):
                start_vlm()
        best = max(hits, key=lambda h: h.conf, default=None)
        return best if best and best.conf >= 0.45 else None
