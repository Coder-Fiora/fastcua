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


def recognize(frame: Frame, languages=("zh-Hans", "en-US"), accurate: bool = True) -> list[OCRLine]:
    data = frame.encode_jpeg(90)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(data, len(data)), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate if accurate
                             else Vision.VNRequestTextRecognitionLevelFast)
    req.setUsesLanguageCorrection_(False)
    req.setRecognitionLanguages_(list(languages))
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


def find(label: str, lines: list[OCRLine], frame: Frame) -> list[tuple[float, Rect, str]]:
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
    res.sort(key=lambda x: -x[0])
    return res


def contains_text(lines: list[OCRLine], text: str) -> bool:
    q = _norm(text)
    return any(q in _norm(l.text) for l in lines) if q else False
