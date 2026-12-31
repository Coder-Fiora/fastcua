"""Native macOS Vision OCR (Neural Engine accelerated, zero extra model download)."""
from __future__ import annotations

from dataclasses import dataclass

import Vision
from Foundation import NSData, NSMakeRange

from .geometry import Frame, Rect


@dataclass
class OCRLine:
    text: str
    rect: Rect          # screen points
    conf: float
    _cand: object = None  # VNRecognizedText, used for sub-string boxes

    def sub_rect(self, frame: Frame, start: int, length: int) -> Rect:
        """Screen rect of text[start:start+length] (falls back to whole line)."""
        if self._cand is not None:
            try:
                obs, _err = self._cand.boundingBoxForRange_error_(NSMakeRange(start, length), None)
                if obs is not None:
                    return _norm_box_to_screen(obs.boundingBox(), frame)
            except Exception:
                pass
        return self.rect


def _norm_box_to_screen(bb, frame: Frame) -> Rect:
    # Vision: normalized, origin bottom-left
    x = bb.origin.x * frame.width
    y = (1.0 - bb.origin.y - bb.size.height) * frame.height
    w = bb.size.width * frame.width
    h = bb.size.height * frame.height
    return frame.rect_to_screen(Rect(x, y, w, h))


def _frame_to_cgimage(frame: Frame):
    """Build a Quartz CGImage directly from an RGB numpy array (skips JPEG encode + decode)."""
    import cv2
    import Quartz

    img = frame.image
    h, w = img.shape[:2]
    if img.ndim == 3 and img.shape[2] == 3:
        rgba = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
    elif img.ndim == 3 and img.shape[2] == 4:
        rgba = img if img.flags["C_CONTIGUOUS"] else img.copy()
    else:
        rgba = cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    raw = rgba.tobytes()
    provider = Quartz.CGDataProviderCreateWithCFData(NSData.dataWithBytes_length_(raw, len(raw)))
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    return Quartz.CGImageCreate(
        w, h, 8, 32, w * 4, cs,
        Quartz.kCGBitmapByteOrderDefault | Quartz.kCGImageAlphaNoneSkipLast,
        provider, None, False, Quartz.kCGRenderingIntentDefault,
    )


def recognize(
    frame: Frame,
    languages=("zh-Hans", "en-US"),
    accurate: bool = True,
    *,
    roi: Rect | None = None,
    min_text_height: float | None = None,
) -> list[OCRLine]:
    if roi is not None:
        try:
            frame = frame.crop_screen(roi)
        except ValueError:
            return []
    elif frame.px_per_pt > 1.5 and max(frame.width, frame.height) > 1600:
        frame = frame.resized(1600)
    if frame.width <= 2 or frame.height <= 2:
        return []
    handler = None
    try:
        cg = _frame_to_cgimage(frame)
        if cg is not None:
            handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
    except Exception:
        handler = None
    if handler is None:
        data = frame.encode_jpeg(90)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
            NSData.dataWithBytes_length_(data, len(data)), None
        )
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate if accurate
                             else Vision.VNRequestTextRecognitionLevelFast)
    use_lc = any(str(lang).lower().startswith("zh") for lang in (languages or ()))
    req.setUsesLanguageCorrection_(use_lc)
    req.setRecognitionLanguages_(list(languages))
    mth = min_text_height
    if mth is None and frame.height >= 400:
        mth = max(0.005, 7.0 / frame.height)
    if mth and mth > 0:
        try:
            req.setMinimumTextHeight_(float(mth))
        except Exception:
            pass
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision OCR failed: {err}")
    out: list[OCRLine] = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        c = cands[0]
        out.append(OCRLine(str(c.string()), _norm_box_to_screen(obs.boundingBox(), frame), float(c.confidence()), c))
    return out


def _norm(s: str) -> str:
    return "".join(s.lower().split())


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def _cjk_fuzzy_hit(q: str, t: str) -> bool:
    """Allow 1-char substitution tolerance for CJK queries of length >= 3 (e.g. 待处理 vs 忌处理)."""
    n = len(q)
    if n < 3 or not _has_cjk(q) or len(t) < n:
        return False
    for i in range(len(t) - n + 1):
        mismatches = 0
        for a, b in zip(q, t[i:i + n]):
            if a != b:
                mismatches += 1
                if mismatches > 1:
                    break
        if mismatches <= 1:
            return True
    return False


def find(
    label: str,
    lines: list[OCRLine],
    frame: Frame,
    *,
    near: tuple[float, float] | None = None,
) -> list[tuple[float, Rect, str]]:
    """Return [(score, screen_rect, text)] best first. Uses sub-string boxes for precision."""
    q = _norm(label)
    if not q:
        return []
    res = []
    import re
    for ln in lines:
        t = _norm(ln.text)
        if not t:
            continue
        cf = 0.85 + 0.15 * ln.conf  # Vision confidences are coarse (often 0.5/1.0) -> mild weighting only
        if t == q:
            res.append((0.97 * cf + 0.03, ln.rect, ln.text))
            continue
        idx = ln.text.lower().find(label.lower())
        if idx >= 0:
            r = ln.sub_rect(frame, idx, len(label))
            end = idx + len(label)
            boundary = (idx == 0 or not ln.text[idx - 1].isalnum()) and (end >= len(ln.text) or not ln.text[end].isalnum())
            cjk = bool(re.search(r"[\u4e00-\u9fff]", label))
            res.append(((0.88 if boundary or cjk else 0.65) * cf, r, ln.text))
        elif q in t:
            res.append((0.6 * cf, ln.rect, ln.text))
    if not res and len(q) >= 3 and _has_cjk(q):
        for ln in lines:
            t = _norm(ln.text)
            if t and _cjk_fuzzy_hit(q, t):
                cf = 0.85 + 0.15 * ln.conf
                res.append((0.72 * cf, ln.rect, ln.text))
    if near is not None:
        nx, ny = near
        res.sort(key=lambda x: (-round(x[0], 1), (x[1].cx - nx) ** 2 + (x[1].cy - ny) ** 2))
    else:
        res.sort(key=lambda x: -x[0])
    return res


def contains_text(lines: list[OCRLine], text: str) -> bool:
    q = _norm(text)
    if not q:
        return False
    if any(q in _norm(l.text) for l in lines):
        return True
    if len(q) >= 3 and _has_cjk(q):
        return any(_cjk_fuzzy_hit(q, _norm(l.text)) for l in lines)
    return False


def summarize(lines: list[OCRLine], limit: int = 80) -> str:
    """Compact coordinate-tagged OCR summary shared by CLI observe and L2 planner."""
    return "\n".join(f"({ln.rect.cx:.0f},{ln.rect.cy:.0f}) {ln.text}" for ln in lines[:limit])
