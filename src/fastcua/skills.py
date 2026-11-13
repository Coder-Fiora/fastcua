"""L0: compile successful trajectories into replayable skills with multi-anchor validation.

Each step stores anchors in decreasing robustness: AX signature → OCR label → image template
(+ expected relative position in the window). Replay validates anchors; any miss falls back to L1.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import ax, ocr
from .geometry import Frame, Rect
from .grounding import Hit, Perception
from .plan import Step

TPL_HALF_PT = 24  # template = 48x48 pt patch around the click point


def normalize_task(task: str, params: dict[str, str]) -> str:
    t = " ".join(task.split())
    for k, v in sorted(params.items(), key=lambda kv: -len(kv[1])):
        if v:
            t = t.replace(v, "{" + k + "}")
    return t


def templatize(text: str | None, params: dict[str, str]) -> str | None:
    if not text:
        return text
    for k, v in sorted(params.items(), key=lambda kv: -len(kv[1])):
        if v:
            text = text.replace(v, "{" + k + "}")
    return text


def fill(text: str | None, params: dict[str, str]) -> str | None:
    if not text:
        return text
    for k, v in params.items():
        text = text.replace("{" + k + "}", v)
    return text


@dataclass
class Anchor:
    ax_sig: dict | None = None
    label: str | None = None
    rel: tuple[float, float] | None = None   # click point relative to window (0..1)
    tpl: str | None = None                   # template png filename
    tpl_px_per_pt: float = 2.0


@dataclass
class SkillStep:
    step: dict
    anchor: Anchor | None = None


@dataclass
class Skill:
    key: str
    task: str
    bundle: str
    steps: list[SkillStep] = field(default_factory=list)
    successes: int = 0
    failures: int = 0
    updated: float = field(default_factory=time.time)


class SkillStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(task_norm: str, bundle: str) -> str:
        return hashlib.sha1(f"{bundle}|{task_norm}".encode()).hexdigest()[:16]

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def load(self, key: str) -> Skill | None:
        p = self._path(key)
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        steps = [SkillStep(s["step"], Anchor(**s["anchor"]) if s.get("anchor") else None) for s in d.pop("steps")]
        return Skill(steps=steps, **d)

    def save(self, sk: Skill) -> None:
        sk.updated = time.time()
        d = {k: v for k, v in sk.__dict__.items() if k != "steps"}
        d["steps"] = [{"step": s.step, "anchor": s.anchor.__dict__ if s.anchor else None} for s in sk.steps]
        self._path(sk.key).write_text(json.dumps(d, ensure_ascii=False, indent=1))

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)
        for f in self.root.glob(f"{key}_*.png"):
            f.unlink()

    def list(self) -> list[Skill]:
        out = []
        for p in sorted(self.root.glob("*.json")):
            try:
                s = self.load(p.stem)
                if s:
                    out.append(s)
            except Exception:
                pass
        return out

    def find_for_task(self, task_norm: str, bundle: str) -> Skill | None:
        """Match exact (task, bundle) first; fall back to cross-bundle skills that start with open_app."""
        sk = self.load(self.make_key(task_norm, bundle))
        if sk is not None:
            return sk
        cands = [s for s in self.list() if s.task == task_norm and s.steps and s.steps[0].step.get("action") == "open_app"]
        if not cands:
            return None
        return max(cands, key=lambda s: (s.successes - s.failures, s.updated))

    # -------- recording --------
    def make_anchor(self, key: str, idx: int, hit: Hit, p: Perception) -> Anchor:
        a = Anchor()
        if hit.node is not None:
            a.ax_sig = hit.node.signature()
        if hit.source in ("ocr", "anchor-ocr") and hit.detail:
            a.label = hit.detail
        win = p.frame.screen_rect
        a.rel = ((hit.x - win.x) / max(1, win.w), (hit.y - win.y) / max(1, win.h))
        try:
            patch = p.frame.crop_screen(Rect(hit.x - TPL_HALF_PT, hit.y - TPL_HALF_PT, 2 * TPL_HALF_PT, 2 * TPL_HALF_PT))
            if patch.image.size and patch.image.std() > 6:  # skip flat, featureless patches
                name = f"{key}_{idx}.png"
                cv2.imwrite(str(self.root / name), patch.image[:, :, ::-1])
                a.tpl, a.tpl_px_per_pt = name, p.frame.px_per_pt
        except Exception:
            pass
        return a

    # -------- replay locating --------
    def locate(self, a: Anchor, step: Step, p: Perception) -> Hit | None:
        t0 = time.monotonic()
        win = p.frame.screen_rect
        exp = (win.x + a.rel[0] * win.w, win.y + a.rel[1] * win.h) if a.rel else None

        def near(x, y, tol=0.25):
            if exp is None:
                return True
            return abs(x - exp[0]) <= tol * win.w + 40 and abs(y - exp[1]) <= tol * win.h + 40

        if a.ax_sig:
            n = ax.find_by_signature(a.ax_sig, p.ax_nodes())
            if n is not None and n.rect is not None:
                return Hit(n.rect.cx, n.rect.cy, "anchor-ax", 0.95, n.rect, n, (time.monotonic() - t0) * 1000)
        label = step.label or a.label
        if label:
            need_acc = p.cfg.ocr_accurate or not label.isascii()
            for sc, r, text in ocr.find(label, p.ocr_lines(accurate=need_acc), p.frame):
                if sc >= 0.6 and near(r.cx, r.cy):
                    return Hit(r.cx, r.cy, "anchor-ocr", 0.9, r, None, (time.monotonic() - t0) * 1000, text)
        if a.tpl and (self.root / a.tpl).exists():
            h = self._match_template(a, p.frame, exp)
            if h:
                h.ms = (time.monotonic() - t0) * 1000
                return h
        return None

    def _match_template(self, a: Anchor, frame: Frame, exp) -> Hit | None:
        tpl = cv2.imread(str(self.root / a.tpl))
        if tpl is None:
            return None
        tpl = tpl[:, :, ::-1]
        s = frame.px_per_pt / a.tpl_px_per_pt  # compensate Retina / scaling differences
        if abs(s - 1) > 0.02:
            tpl = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = frame.image
        if tpl.shape[0] >= img.shape[0] or tpl.shape[1] >= img.shape[1]:
            return None
        g_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        g_tpl = cv2.cvtColor(np.ascontiguousarray(tpl), cv2.COLOR_RGB2GRAY)
        res = cv2.matchTemplate(g_img, g_tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx < 0.88:
            return None
        cx_px, cy_px = loc[0] + g_tpl.shape[1] / 2, loc[1] + g_tpl.shape[0] / 2
        x, y = frame.to_screen(cx_px, cy_px)
        if exp is not None:
            win = frame.screen_rect
            if abs(x - exp[0]) > 0.35 * win.w + 40 or abs(y - exp[1]) > 0.35 * win.h + 40:
                return None
        return Hit(x, y, "anchor-tpl", float(mx), None, None, detail=f"tpl={mx:.2f}")
