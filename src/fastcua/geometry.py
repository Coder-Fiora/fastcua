"""Coordinate system handling — the #1 source of GUI-agent bugs.

Conventions (macOS):
  * "screen points": global logical coordinates, origin = top-left of the primary display,
    y grows downward. Secondary displays may have negative coords. CGEvent and AX use these.
  * "image pixels": pixel coords inside a captured (and possibly cropped/resized) image.

A `Frame` carries an image plus the affine mapping image-pixels -> screen-points, so every
crop/resize keeps the mapping exact and no caller ever has to think about Retina / offsets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def intersect(self, o: "Rect") -> "Rect | None":
        x1, y1 = max(self.x, o.x), max(self.y, o.y)
        x2, y2 = min(self.x + self.w, o.x + o.w), min(self.y + self.h, o.y + o.h)
        if x2 <= x1 or y2 <= y1:
            return None
        return Rect(x1, y1, x2 - x1, y2 - y1)

    def expand(self, m: float) -> "Rect":
        return Rect(self.x - m, self.y - m, self.w + 2 * m, self.h + 2 * m)


@dataclass
class Frame:
    """An RGB image (H, W, 3, uint8) + mapping to screen points.

    screen_x = origin_x + px / px_per_pt
    """
    image: np.ndarray
    origin_x: float
    origin_y: float
    px_per_pt: float
    ts: float = field(default_factory=time.monotonic)
    px_per_pt_y: float | None = None
    _jpeg_cache: dict[int, bytes] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def scale_y(self) -> float:
        return self.px_per_pt if self.px_per_pt_y is None else self.px_per_pt_y

    @property
    def screen_rect(self) -> Rect:
        return Rect(self.origin_x, self.origin_y, self.width / self.px_per_pt, self.height / self.scale_y)

    # ---- mapping ----
    def to_screen(self, px: float, py: float) -> tuple[float, float]:
        return (self.origin_x + px / self.px_per_pt, self.origin_y + py / self.scale_y)

    def from_screen(self, sx: float, sy: float) -> tuple[float, float]:
        return ((sx - self.origin_x) * self.px_per_pt, (sy - self.origin_y) * self.scale_y)

    def rel1000_to_screen(self, rx: float, ry: float) -> tuple[float, float]:
        return self.to_screen(rx / 1000.0 * self.width, ry / 1000.0 * self.height)

    def rect_to_screen(self, r: Rect) -> Rect:
        x, y = self.to_screen(r.x, r.y)
        return Rect(x, y, r.w / self.px_per_pt, r.h / self.scale_y)

    # ---- transforms (mapping preserved) ----
    def crop_screen(self, r: Rect) -> "Frame":
        """Crop by a rect given in screen points (clamped to >=1x1 px within the frame)."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("cannot crop an empty frame")
        inter = r.intersect(self.screen_rect)
        if inter is None:
            raise ValueError(f"crop rect {r} outside frame {self.screen_rect}")
        fx0, fy0 = self.from_screen(inter.x, inter.y)
        fx1, fy1 = self.from_screen(inter.x + inter.w, inter.y + inter.h)
        x0 = max(0, min(self.width - 1, int(round(fx0))))
        y0 = max(0, min(self.height - 1, int(round(fy0))))
        x1 = max(x0 + 1, min(self.width, int(round(fx1))))
        y1 = max(y0 + 1, min(self.height, int(round(fy1))))
        img = self.image[y0:y1, x0:x1]
        ox, oy = self.to_screen(x0, y0)
        return Frame(img, ox, oy, self.px_per_pt, self.ts, self.px_per_pt_y)

    def resized(self, max_side: int) -> "Frame":
        """Downscale so the longer side <= max_side (never upscales)."""
        h, w = self.image.shape[:2]
        s = max(h, w)
        if s <= max_side:
            return self
        import cv2
        f = max_side / s
        nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
        img = cv2.resize(self.image, (nw, nh), interpolation=cv2.INTER_AREA)
        return Frame(img, self.origin_x, self.origin_y, self.px_per_pt * (nw / w), self.ts, self.scale_y * (nh / h))

    def encode_jpeg(self, quality: int = 80) -> bytes:
        cached = self._jpeg_cache.get(quality)
        if cached is not None:
            return cached
        import cv2
        ok, buf = cv2.imencode(".jpg", self.image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        data = buf.tobytes()
        self._jpeg_cache[quality] = data
        return data

    def encode_png(self) -> bytes:
        import cv2
        ok, buf = cv2.imencode(".png", self.image[:, :, ::-1])
        if not ok:
            raise RuntimeError("png encode failed")
        return buf.tobytes()


_ROI_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "top": (0.0, 0.0, 1.0, 0.35),
    "header": (0.0, 0.0, 1.0, 0.16),
    "toolbar": (0.0, 0.0, 1.0, 0.22),
    "sidebar": (0.0, 0.0, 0.28, 1.0),
    "main": (0.22, 0.12, 1.0, 1.0),
    "bottom": (0.0, 0.65, 1.0, 1.0),
    "left": (0.0, 0.0, 0.4, 1.0),
    "right": (0.6, 0.0, 1.0, 1.0),
    "top-left": (0.0, 0.0, 0.45, 0.45),
    "top-right": (0.55, 0.0, 1.0, 0.45),
    "bottom-left": (0.0, 0.55, 0.45, 1.0),
    "bottom-right": (0.55, 0.55, 1.0, 1.0),
    "center": (0.2, 0.2, 0.8, 0.8),
}


def parse_roi(spec, bounds: Rect) -> Rect | None:
    """Resolve an ROI preset name or normalized [x1, y1, x2, y2] box against `bounds`."""
    if not spec:
        return None
    if isinstance(spec, str):
        s = spec.strip().lower().replace("_", "-").replace(" ", "-")
        if s in _ROI_PRESETS:
            vals = _ROI_PRESETS[s]
        else:
            parts = [p for p in s.replace(";", ",").split(",") if p.strip()]
            if len(parts) != 4:
                return None
            try:
                vals = tuple(float(p) for p in parts)
            except ValueError:
                return None
    elif isinstance(spec, (list, tuple)) and len(spec) == 4:
        try:
            vals = tuple(float(v) for v in spec)
        except (TypeError, ValueError):
            return None
    else:
        return None
    x1, y1, x2, y2 = vals
    x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
    y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    r = Rect(bounds.x + x1 * bounds.w, bounds.y + y1 * bounds.h, (x2 - x1) * bounds.w, (y2 - y1) * bounds.h)
    return r.intersect(bounds)
