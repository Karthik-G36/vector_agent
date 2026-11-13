"""
Region map: connected shapes of the palette label map and their geometry.

Every later stage reasons about REGIONS instead of loose pixels:
  - feature_scale()   — how much to upscale so the thinnest strokes and the
                        smallest holes (the counter of an 'e') are big enough
                        to survive smoothing and tracing.
  - build_regions()   — per-region colour, area, bbox, hole count and stroke
                        width; used by the quality checks and the repair loop.
  - count_holes()     — topology of a binary mask (holes per component).

All functions use OpenCV only (no SciPy / scikit-image dependency).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

# Feature-size driven working scale.
TARGET_FEATURE_PX = 5.0       # thinnest stroke / smallest hole after scaling
MAX_FEATURE_UPSCALE = 3.0     # never upscale more than this on top of the working size
MIN_USEFUL_UPSCALE = 1.2      # smaller gains are not worth the extra work
MAX_TOTAL_UPSCALE = 6.0       # relative to the ORIGINAL image: finer "features" are noise
_FEATURE_PERCENTILE = 3       # thinnest features (a few small letter counters are enough)
_MIN_FEATURES = 3             # need at least this many thin features to act


def max_working_pixels() -> int:
    """Pixel budget for the (upscaled) working image — env MAX_WORKING_MP."""
    try:
        mp = float(os.getenv("MAX_WORKING_MP", "10"))
    except ValueError:
        mp = 10.0
    return int(max(1.0, mp) * 1_000_000)


@dataclass
class Region:
    id: int
    label: int                    # palette index
    area: int
    bbox: tuple[int, int, int, int]   # x, y, w, h
    holes: int
    width: float                  # max inscribed diameter (stroke width), px
    tags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "area": self.area, "bbox": list(self.bbox),
                "holes": self.holes, "width": round(self.width, 2), "tags": self.tags}


def _component_max(values: np.ndarray, comp: np.ndarray, n: int) -> np.ndarray:
    """Per-component maximum of `values` (comp: label image from connectedComponents)."""
    out = np.zeros(n, np.float32)
    sel = values > 0
    np.maximum.at(out, comp[sel], values[sel])
    return out


def count_holes(mask: np.ndarray, min_hole_px: int = 1) -> int:
    """Number of holes (enclosed background regions >= min_hole_px) in a binary mask."""
    m = mask.astype(np.uint8)
    if not m.any():
        return 0
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    holes = 0
    for i, h in enumerate(hierarchy[0]):
        if h[3] >= 0:   # has a parent -> it is a hole contour
            # contourArea of a hole contour runs along foreground pixel centres;
            # add the perimeter/2 so 1-px holes are counted with ~1 px area.
            area = cv2.contourArea(contours[i]) + cv2.arcLength(contours[i], True) / 2 + 1
            if area >= min_hole_px:
                holes += 1
    return holes


def _thin_feature_widths(labels: np.ndarray, min_area: int) -> np.ndarray:
    """
    Widths (max inscribed diameter) of the regions of every colour — strokes,
    letter stems, the counters of small letters, dots. Tiny specks (< 10 px
    unless elongated) and regions touching the image border are ignored.
    """
    widths = []
    for k in np.unique(labels):
        mask = (labels == k).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            continue
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        diam = 2.0 * _component_max(dist, comp, n)
        area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
        bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
        touches_border = ((stats[:, cv2.CC_STAT_LEFT] == 0) | (stats[:, cv2.CC_STAT_TOP] == 0)
                          | (stats[:, cv2.CC_STAT_LEFT] + bw >= labels.shape[1])
                          | (stats[:, cv2.CC_STAT_TOP] + bh >= labels.shape[0]))
        # Elongated shapes (strokes, slit counters) from min_area px, any shape
        # from 10 px (small round counters, dots); 1-2 px JPEG specks never count.
        ok = ((area >= min_area) & (diam > 0) & ~touches_border
              & ((area >= 2.0 * diam * diam) | (area >= 10)))
        ok[0] = False
        widths.append(diam[ok])
    return np.concatenate(widths) if widths else np.zeros(0, np.float32)


def feature_scale(labels: np.ndarray, current_upscale: float = 1.0,
                  current_pixels: int | None = None) -> tuple[float, dict]:
    """
    Extra upscale factor so that the thinnest features reach TARGET_FEATURE_PX,
    limited by MAX_FEATURE_UPSCALE, MAX_TOTAL_UPSCALE (relative to the original
    image; current_upscale = working size / original size) and the working
    pixel budget. Returns (factor, stats); factor 1.0 means "no change needed".
    """
    widths = _thin_feature_widths(labels, min_area=6)
    stats = {"thin_features": int(len(widths))}
    if len(widths) < _MIN_FEATURES:
        return 1.0, stats
    thinnest = float(np.percentile(widths, _FEATURE_PERCENTILE))
    stats["thinnest_px"] = round(thinnest, 2)
    want = TARGET_FEATURE_PX / max(thinnest, 0.5)
    pixels = current_pixels if current_pixels is not None else labels.size
    budget = (max_working_pixels() / max(pixels, 1)) ** 0.5
    total_cap = MAX_TOTAL_UPSCALE / max(current_upscale, 1e-6)
    factor = float(min(want, MAX_FEATURE_UPSCALE, budget, total_cap))
    stats["budget_limited"] = bool(budget < min(want, MAX_FEATURE_UPSCALE, total_cap))
    if factor < MIN_USEFUL_UPSCALE:
        return 1.0, stats
    return factor, stats


def build_regions(labels: np.ndarray, min_area: int = 12) -> list[Region]:
    """Connected regions of every palette colour with their geometry."""
    regions: list[Region] = []
    rid = 0
    for k in np.unique(labels):
        if k < 0:
            continue
        mask = (labels == k).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            continue
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        diam = 2.0 * _component_max(dist, comp, n)
        for c in range(1, n):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x, y, w, h = (int(stats[c, cv2.CC_STAT_LEFT]), int(stats[c, cv2.CC_STAT_TOP]),
                          int(stats[c, cv2.CC_STAT_WIDTH]), int(stats[c, cv2.CC_STAT_HEIGHT]))
            sub = comp[y:y + h, x:x + w] == c
            regions.append(Region(rid, int(k), area, (x, y, w, h), count_holes(sub, 2), float(diam[c])))
            rid += 1
    return regions
