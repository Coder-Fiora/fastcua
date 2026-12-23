"""L0: compile successful trajectories into replayable skills with multi-anchor validation.

Each step stores anchors in decreasing robustness: AX signature → OCR label → image template
(+ expected relative position in the window). Replay validates anchors; any miss falls back to L1.
"""
from __future__ import annotations

import hashlib
import json
import re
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


def _sub_values(text: str, params: dict[str, str]) -> str:
    items = [(str(k), str(v)) for k, v in params.items() if v]
    if not items:
        return text
    items.sort(key=lambda kv: -len(kv[1]))
    val_to_key: dict[str, str] = {}
    parts: list[str] = []
    for k, v in items:
        if v in val_to_key:
            continue
        val_to_key[v] = k
        pat = re.escape(v)
        if v[0].isascii() and (v[0].isalnum() or v[0] == "_"):
            pat = r"(?<![A-Za-z0-9_])" + pat
        if v[-1].isascii() and (v[-1].isalnum() or v[-1] == "_"):
            pat = pat + r"(?![A-Za-z0-9_])"
        parts.append(pat)
    if not parts:
        return text
    return re.sub("|".join(parts), lambda m: "{" + val_to_key[m.group(0)] + "}", text)


def normalize_task(task: str, params: dict[str, str]) -> str:
    return _sub_values(" ".join(task.split()), params)


def templatize(text: str | None, params: dict[str, str]) -> str | None:
    if not text:
        return text
    return _sub_values(text, params)


def fill(text: str | None, params: dict[str, str]) -> str | None:
    if not text or not params:
        return text
    return re.sub(r"\{([A-Za-z0-9_]+)\}", lambda m: str(params[m.group(1)]) if m.group(1) in params else m.group(0), text)


_FILLER_RE = re.compile(r"(?:请|帮我|麻烦|一下|里面|里|中|\bplease\b|\bcan you\b|\bcould you\b)", re.I)


def _norm_for_sim(text: str) -> str:
    s = _FILLER_RE.sub("", (text or "").lower())
    s = re.sub(r"[\s，,。\.！？!?:：;；'\"()（）\[\]【】]+", "", s)
    return s


def _ngrams(s: str, n: int = 2) -> set[str]:
    if not s:
        return set()
    if len(s) < n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def task_similarity(a: str, b: str) -> float:
    """Lightweight lexical similarity (character bi-gram Jaccard + char set overlap)."""
    na, nb = _norm_for_sim(a), _norm_for_sim(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ga, gb = _ngrams(na, 2), _ngrams(nb, 2)
    bi = len(ga & gb) / max(1, len(ga | gb))
    ca, cb = set(na), set(nb)
    ch = len(ca & cb) / max(1, len(ca | cb))
    return 0.7 * bi + 0.3 * ch


def extract_template_params(template: str, task_raw: str) -> dict[str, str] | None:
    """Extract `{param}` values from a raw task string matching a parameterized skill template."""
    if "{" not in template:
        return None
    parts: list[str] = []
    seen: set[str] = set()
    pos = 0
    for m in re.finditer(r"\{([A-Za-z0-9_]+)\}", template):
        lit = template[pos:m.start()]
        if lit:
            parts.append(re.sub(r"\\\s+", r"\\s*", re.escape(lit)))
        name = m.group(1)
        if name in seen:
            parts.append(f"(?P={name})")
        else:
            seen.add(name)
            parts.append(f"(?P<{name}>.+?)")
        pos = m.end()
    tail = template[pos:]
    if tail:
        parts.append(re.sub(r"\\\s+", r"\\s*", re.escape(tail)))
    if not seen:
        return None
    rx = "^" + "".join(parts) + "$"
    try:
        hit = re.match(rx, " ".join((task_raw or "").split()), re.I)
    except re.error:
        return None
    if not hit:
        return None
    out = {k: v.strip() for k, v in hit.groupdict().items() if v and v.strip()}
    return out if len(out) == len(seen) else None


@dataclass
class Anchor:
    ax_sig: dict | None = None
    label: str | None = None
    rel: tuple[float, float] | None = None   # click point relative to window (0..1)
    tpl: str | None = None                   # template png filename
    tpl_px_per_pt: float = 2.0
    parameterized: bool = False              # True when label/ax_sig contains {param} placeholders


def templatize_anchor(a: Anchor | None, params: dict[str, str]) -> Anchor | None:
    """Parameterize ax_sig and label on a recorded Anchor so replay with new params targets the new value."""
    if a is None or not params:
        return a
    sig = None
    changed = False
    if a.ax_sig:
        sig = dict(a.ax_sig)
        for k in ("title", "desc", "ident"):
            if sig.get(k):
                nt = templatize(sig[k], params)
                if nt != sig[k]:
                    changed = True
                sig[k] = nt
    lbl = templatize(a.label, params) if a.label else a.label
    if lbl != a.label:
        changed = True
    return Anchor(
        ax_sig=sig if sig is not None else a.ax_sig,
        label=lbl,
        rel=a.rel,
        tpl=None if changed else a.tpl,  # static image patch of old param text would mis-match new param
        tpl_px_per_pt=a.tpl_px_per_pt,
        parameterized=a.parameterized or changed,
    )


def fill_anchor(a: Anchor | None, params: dict[str, str]) -> Anchor | None:
    """Fill {param} placeholders inside a skill step's Anchor before replay."""
    if a is None or not params:
        return a
    sig = None
    if a.ax_sig:
        sig = dict(a.ax_sig)
        for k in ("title", "desc", "ident"):
            if sig.get(k):
                sig[k] = fill(sig[k], params)
    lbl = fill(a.label, params) if a.label else a.label
    return Anchor(
        ax_sig=sig if sig is not None else a.ax_sig,
        label=lbl,
        rel=a.rel,
        tpl=a.tpl,
        tpl_px_per_pt=a.tpl_px_per_pt,
        parameterized=a.parameterized,
    )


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
        try:
            d = json.loads(p.read_text())
            if not isinstance(d, dict):
                return None
            raw_steps = d.pop("steps", [])
            anchor_fields = Anchor.__dataclass_fields__
            steps = []
            for s in raw_steps:
                if not isinstance(s, dict) or not isinstance(s.get("step"), dict):
                    return None
                raw_a = s.get("anchor")
                anc = Anchor(**{k: v for k, v in raw_a.items() if k in anchor_fields}) if isinstance(raw_a, dict) else None
                steps.append(SkillStep(s["step"], anc))
            skill_fields = Skill.__dataclass_fields__
            return Skill(steps=steps, **{k: v for k, v in d.items() if k in skill_fields})
        except (json.JSONDecodeError, TypeError, KeyError, ValueError, OSError):
            return None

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

    def find_match(
        self,
        task_raw: str,
        bundle: str,
        params: dict[str, str] | None = None,
        *,
        min_similarity: float = 0.72,
    ) -> tuple[Skill | None, dict[str, str], float]:
        """Find exact, auto-parameterized template, or fuzzy skill match.

        Returns `(skill, merged_params, score)`. Exact match has score 1.0.
        """
        merged = dict(params or {})
        task_norm = normalize_task(task_raw, merged)
        exact = self.find_for_task(task_norm, bundle)
        if exact is not None:
            return exact, merged, 1.0

        all_skills = self.list()
        if not all_skills:
            return None, merged, 0.0

        def _eligible(s: Skill) -> bool:
            if s.bundle == bundle or not s.bundle:
                return True
            return bool(s.steps and s.steps[0].step.get("action") == "open_app")

        pool = [s for s in all_skills if _eligible(s)]
        if not pool:
            return None, merged, 0.0

        # 1) Parameterized template regex extraction (e.g. "在 Safari 搜索 {q}")
        best_tpl: tuple[float, Skill, dict[str, str]] | None = None
        for s in pool:
            if "{" not in s.task:
                continue
            extracted = extract_template_params(s.task, task_raw)
            if extracted is not None:
                cand_params = {**extracted, **merged}
                score = 0.96 + min(0.03, 0.005 * max(0, s.successes - s.failures))
                if best_tpl is None or score > best_tpl[0]:
                    best_tpl = (score, s, cand_params)
        if best_tpl is not None:
            return best_tpl[1], best_tpl[2], best_tpl[0]

        # 2) Fuzzy lexical similarity (character bi-gram + token Jaccard) for non-parameterized skills
        best_fuzzy: tuple[float, Skill] | None = None
        for s in pool:
            if "{" in s.task:
                continue
            sim = task_similarity(task_norm, s.task)
            if sim >= min_similarity:
                if best_fuzzy is None or sim > best_fuzzy[0] or (
                    sim == best_fuzzy[0] and (s.successes - s.failures) > (best_fuzzy[1].successes - best_fuzzy[1].failures)
                ):
                    best_fuzzy = (sim, s)
        if best_fuzzy is not None:
            return best_fuzzy[1], merged, best_fuzzy[0]
        return None, merged, 0.0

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
        win = p.screen_rect
        exp = (win.x + a.rel[0] * win.w, win.y + a.rel[1] * win.h) if a.rel else None

        def near(x, y, tol=0.25):
            if exp is None or a.parameterized:
                return True
            return abs(x - exp[0]) <= tol * win.w + 40 and abs(y - exp[1]) <= tol * win.h + 40

        if a.ax_sig:
            n = ax.find_by_signature(a.ax_sig, p.ax_nodes(), visible=win, near=None if a.parameterized else exp)
            if n is not None and n.rect is not None and near(n.rect.cx, n.rect.cy, tol=0.35):
                return Hit(n.rect.cx, n.rect.cy, "anchor-ax", 0.95, n.rect, n, (time.monotonic() - t0) * 1000)
        label = step.label or a.label
        if label:
            need_acc = p.cfg.ocr_accurate or not label.isascii()
            for sc, r, text in ocr.find(label, p.ocr_lines(accurate=need_acc), p.frame, near=None if a.parameterized else exp):
                if sc >= 0.6 and near(r.cx, r.cy):
                    return Hit(r.cx, r.cy, "anchor-ocr", 0.9, r, None, (time.monotonic() - t0) * 1000, text)
        if not a.parameterized and a.tpl and (self.root / a.tpl).exists():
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
        scaled = abs(s - 1) > 0.02
        if scaled:
            interp = cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA
            tpl = cv2.resize(tpl, None, fx=s, fy=s, interpolation=interp)

        # Two-stage crop around expected position: tight window first (~10x faster on Retina),
        # expanding to full 0.35 tolerance only if the element moved significantly.
        win = frame.screen_rect
        tpl_w_pt = tpl.shape[1] / max(0.25, frame.px_per_pt)
        tpl_h_pt = tpl.shape[0] / max(0.25, frame.scale_y)
        g_tpl = cv2.cvtColor(np.ascontiguousarray(tpl), cv2.COLOR_RGB2GRAY)
        thresh = 0.85 if abs(s - 1) > 0.2 else 0.88

        search_frames: list[Frame] = []
        if exp is not None:
            for frac, pad in ((0.14, 48.0), (0.35, 40.0)):
                hw = frac * win.w + pad + tpl_w_pt
                hh = frac * win.h + pad + tpl_h_pt
                roi = Rect(exp[0] - hw, exp[1] - hh, 2 * hw, 2 * hh).intersect(win)
                if roi is not None and roi.w > tpl_w_pt + 2 and roi.h > tpl_h_pt + 2:
                    try:
                        search_frames.append(frame.crop_screen(roi))
                    except ValueError:
                        pass
        if not search_frames:
            search_frames = [frame]

        for search_frame in search_frames:
            img = search_frame.image
            if tpl.shape[0] >= img.shape[0] or tpl.shape[1] >= img.shape[1]:
                continue
            g_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            res = cv2.matchTemplate(g_img, g_tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx < thresh:
                continue
            cx_px, cy_px = loc[0] + g_tpl.shape[1] / 2, loc[1] + g_tpl.shape[0] / 2
            x, y = search_frame.to_screen(cx_px, cy_px)
            if exp is not None:
                if abs(x - exp[0]) > 0.35 * win.w + 40 or abs(y - exp[1]) > 0.35 * win.h + 40:
                    continue
            return Hit(x, y, "anchor-tpl", float(mx), None, None, detail=f"tpl={mx:.2f}")
        return None
