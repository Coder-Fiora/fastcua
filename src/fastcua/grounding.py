"""L1 grounding: AX-first (10-40ms), then smart Fast/Accurate OCR + hedged local VLM.

Perception results (AX snapshot, OCR) are cached per frame; AX can be prefetched in the
background right after the screen settles.
"""
from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from . import ax, ocr, vlm
from .capture import capture_active_window
from .config import Config
from .geometry import Frame, Rect
from .plan import Step

_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="perc")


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
    """One observation of the active window, with lazily/prefetched AX + OCR."""

    def __init__(self, cfg: Config, frame: Frame | None = None, info: dict | None = None):
        self.cfg = cfg
        if frame is None:
            frame, info = capture_active_window()
        self.frame = frame
        self.info = info or {}
        self._ax: Future | None = None
        self._ocr_fast: Future | None = None
        self._ocr_acc: Future | None = None
        self.timings: dict[str, float] = {}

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
                if not ax.is_trusted():
                    return []
                pid = self.info.get("pid") or ax.frontmost_pid()
                nodes = ax.snapshot(pid, include_menubar=False, max_nodes=self.cfg.ax_max_nodes,
                                    time_budget_s=self.cfg.ax_time_budget_s)
                self.timings["ax_ms"] = (time.monotonic() - t) * 1000
                return nodes
            self._ax = _pool.submit(run)
        return self._ax

    def ocr_future(self, accurate: bool | None = None) -> Future:
        acc = self.cfg.ocr_accurate if accurate is None else accurate
        slot = "_ocr_acc" if acc else "_ocr_fast"
        fut = getattr(self, slot)
        if fut is None:
            langs = self.cfg.ocr_languages if acc else ("en-US",)
            def run():
                t = time.monotonic()
                lines = ocr.recognize(self.frame, langs, acc)
                self.timings["ocr_ms"] = (time.monotonic() - t) * 1000
                return lines
            fut = _pool.submit(run)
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
        for n in self.ax_nodes():
            for s in (n.title, n.desc, n.placeholder, n.value):
                if s and q in "".join(s.lower().split()):
                    return True
        if not allow_ocr:
            return False
        need_acc = self.cfg.ocr_accurate or not text.isascii()
        return ocr.contains_text(self.ocr_lines(accurate=need_acc), text)


class Grounder:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _ax_locate(self, step: Step, p: Perception) -> Hit | None:
        if not step.label or not ax.is_trusted():
            return None
        vis = p.frame.screen_rect
        res = ax.find(step.label, p.ax_nodes(), step.role, visible=vis)
        if not res and step.role == "menuitem":
            pid = p.info.get("pid") or ax.frontmost_pid()
            res = ax.find(step.label, ax.snapshot(pid, menubar_only=True, time_budget_s=0.15), step.role)
        if not res:
            return None
        sc, n = res[0]
        if vis.contains(n.rect.cx, n.rect.cy):
            x, y = n.rect.center
        else:
            inter = n.rect.intersect(vis)
            x, y = inter.center if inter is not None else n.rect.center
        return Hit(x, y, "ax", sc, n.rect, n, detail=f"{n.role}:{n.label}")

    def _ocr_locate(self, step: Step, p: Perception, accurate: bool) -> Hit | None:
        if not step.label:
            return None
        res = ocr.find(step.label, p.ocr_lines(accurate=accurate), p.frame)
        if not res:
            return None
        sc, r, text = res[0]
        return Hit(r.cx, r.cy, "ocr", sc, r, detail=text)

    def _vlm_locate(self, step: Step, p: Perception) -> Hit | None:
        desc = step.target or step.label
        if not (desc and self.cfg.grounder.enabled):
            return None
        if step.label and step.target and step.label not in step.target:
            desc = f'{step.target} (text: "{step.label}")'
        f = p.frame.resized(self.cfg.grounder_max_side)
        pt = vlm.ground(self.cfg.grounder, f, desc, self.cfg.grounder_coord_mode)
        if pt is None:
            return None
        return Hit(pt[0], pt[1], "vlm", 0.7, detail=desc)

    def locate(self, step: Step, p: Perception) -> Hit | None:
        """Race AX + smart OCR in parallel (strictly min(AX, OCR)):
        - Native apps: AX wins in ~5-15ms (and provides AXNode for AXPress).
        - Web/Electron ASCII labels: Fast OCR wins in ~25-35ms (beats 130ms+ WebKit AX walks).
        - CJK/non-ASCII labels: AX overlaps with Accurate OCR (~280ms) instead of running serially.
        - Hedge local VLM if neither returns >= 0.85 within vlm_hedge_ms.
        """
        t0 = time.monotonic()
        if step.xy and len(step.xy) >= 2:
            return Hit(float(step.xy[0]), float(step.xy[1]), "xy", 1.0, detail="explicit-xy")
        if step.rel and len(step.rel) >= 2:
            sr = p.frame.screen_rect
            return Hit(sr.x + float(step.rel[0]) * sr.w, sr.y + float(step.rel[1]) * sr.h,
                       "rel", 1.0, detail=f"rel({step.rel[0]:.3f},{step.rel[1]:.3f})")
        futs: dict[Future, str] = {}
        if step.label:
            if ax.is_trusted():
                futs[_pool.submit(self._ax_locate, step, p)] = "ax"
            need_acc = self.cfg.ocr_accurate or not step.label.isascii()
            futs[_pool.submit(self._ocr_locate, step, p, need_acc)] = "ocr"

        vlm_started = False
        hits: list[Hit] = []
        pending = set(futs)
        hedge_deadline = t0 + self.cfg.vlm_hedge_ms / 1000

        def start_vlm():
            nonlocal vlm_started
            if not vlm_started and self.cfg.grounder.enabled and (step.target or step.label):
                vlm_started = True
                f = _pool.submit(self._vlm_locate, step, p)
                futs[f] = "vlm"
                pending.add(f)

        if not step.label:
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
