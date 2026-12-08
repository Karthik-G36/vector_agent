"""
Smart engine: plan -> trace per region -> assemble -> verify -> repair.

This is the "intelligent" vectorizer. Instead of one global tracer call (and
an LLM guessing global parameters), it works on the region map and checks its
own output with measurable criteria (pipeline.quality):

  PLAN     Detail regions: detected text that is small at working size is
           re-labelled and traced from a higher-resolution crop, so letter
           counters and full stops survive.
  TRACE    Each palette colour is a STACKED mask (it also covers the colours
           painted above it, so no seams). Geometric shapes become exact
           primitives (pipeline.shapes: polygons with sharp corners, circles,
           ellipses); everything else is traced by Potrace. Detail regions are
           cut out of the global masks and traced from their own crops.
  VERIFY   Render, compare with the label map: accuracy, edge error, missing
           regions, filled holes, OCR of every detected word.
  REPAIR   Each failing area becomes (or upgrades) a detail region — higher
           resolution, no speck filter — and only those regions are re-traced.
           The best-scoring result is kept; at most `max_rounds` repairs.

Optionally a vision model reviews the best result (pipeline.review) and its
findings are repaired the same way.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.compose import compose_svg
from pipeline.palette import Palette, assign_labels, edge_sigma, refine_labels, unify_text_colours
from pipeline.shapes import extract_primitives
from pipeline.vectorize import (POTRACE_ALPHAMAX, POTRACE_OPTTOLERANCE, POTRACE_TURDSIZE,
                                trace_mask_array)

TEXT_MIN_HEIGHT = 40        # detected words smaller than this (working px) get a hi-res crop
MAX_DETAIL_FACTOR = 6.0
DETAIL_MARGIN = 4           # crop overlap with the global trace (px) — hides seams
DETAIL_PIXEL_BUDGET = 8_000_000
REPAIR_PAD = 6
USE_PRIMITIVES = True
# Only issues that matter visually are repaired: letters / shapes of at least
# this many SOURCE pixels (texture specks of grunge artwork are left alone).
MIN_REPAIR_SOURCE_PX = 12


@dataclass
class DetailRegion:
    x: int
    y: int
    w: int
    h: int
    factor: float
    turdsize: int = POTRACE_TURDSIZE
    reason: str = "text"

    def key(self) -> tuple:
        return (self.x, self.y, self.w, self.h, round(self.factor, 2), self.turdsize)

    def overlaps(self, other: "DetailRegion", pad: int = 0) -> bool:
        return not (self.x + self.w + pad <= other.x or other.x + other.w + pad <= self.x
                    or self.y + self.h + pad <= other.y or other.y + other.h + pad <= self.y)

    def as_dict(self) -> dict:
        return {"bbox": [self.x, self.y, self.w, self.h], "factor": round(self.factor, 2),
                "turdsize": self.turdsize, "reason": self.reason}


@dataclass
class SmartInput:
    work_png: str                  # working-resolution image (RGB or RGBA)
    palette: Palette               # labels at working resolution
    upscale: float                 # working size / original size
    transparent: bool
    text_boxes: list = field(default_factory=list)


@dataclass
class SmartResult:
    report: object | None
    details: list[DetailRegion]
    rounds: list[dict]


# ── planning ──────────────────────────────────────────────────────────────────

def _clip(r: DetailRegion, w: int, h: int) -> DetailRegion | None:
    x0, y0 = max(0, r.x), max(0, r.y)
    x1, y1 = min(w, r.x + r.w), min(h, r.y + r.h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return replace(r, x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def _merge(regions: list[DetailRegion]) -> list[DetailRegion]:
    regions = list(regions)
    merged = True
    while merged:
        merged = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i], regions[j]
                if a.overlaps(b, pad=2):
                    x0, y0 = min(a.x, b.x), min(a.y, b.y)
                    x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
                    regions[i] = DetailRegion(x0, y0, x1 - x0, y1 - y0, max(a.factor, b.factor),
                                              min(a.turdsize, b.turdsize),
                                              a.reason if a.reason == b.reason else f"{a.reason}+{b.reason}")
                    regions.pop(j)
                    merged = True
                    break
            if merged:
                break
    return regions


def _fit_budget(regions: list[DetailRegion]) -> list[DetailRegion]:
    """Scale factors down (never below 1.5) so all crops fit DETAIL_PIXEL_BUDGET."""
    total = sum(r.w * r.h * r.factor ** 2 for r in regions)
    if total <= DETAIL_PIXEL_BUDGET:
        return regions
    shrink = (DETAIL_PIXEL_BUDGET / total) ** 0.5
    return [replace(r, factor=max(1.5, r.factor * shrink)) for r in regions]


def plan_details(inp: SmartInput) -> list[DetailRegion]:
    h, w = inp.palette.labels.shape
    regions = []
    for box in inp.text_boxes:
        if box.h >= TEXT_MIN_HEIGHT:
            continue
        pad = max(2, box.h // 4)
        factor = float(np.clip(TEXT_MIN_HEIGHT / max(box.h, 1), 1.5, 4.0))
        r = _clip(DetailRegion(box.x - pad, box.y - pad, box.w + 2 * pad, box.h + 2 * pad, factor, 2, "text"), w, h)
        if r:
            regions.append(r)
    return _fit_budget(_merge(regions))


def worth_repairing(issue, upscale: float) -> bool:
    """Text and model-reported issues always; region issues only above a size floor."""
    if issue.kind in ("text_mismatch", "vlm"):
        return True
    if issue.kind == "boundary_mismatch":
        # Boundary error is a contour length, so it scales linearly with image
        # resolution rather than with the area of a filled region.
        return issue.area >= max(12, int(4 * upscale))
    return issue.area >= MIN_REPAIR_SOURCE_PX * upscale * upscale


def escalate(details: list[DetailRegion], issues: list, shape: tuple[int, int]) -> list[DetailRegion]:
    """Turn quality issues into new / upgraded detail regions."""
    h, w = shape
    out = [replace(d) for d in details]
    for issue in issues[:80]:
        x, y, bw, bh = issue.bbox
        if bw * bh > 0.25 * w * h:
            continue   # canvas-sized issue (e.g. background holes): a crop cannot help
        box = _clip(DetailRegion(x - REPAIR_PAD, y - REPAIR_PAD, bw + 2 * REPAIR_PAD, bh + 2 * REPAIR_PAD,
                                 2.5, 0, issue.kind), w, h)
        if box is None:
            continue
        hit = [d for d in out if d.overlaps(box)]
        if hit:
            for d in hit:
                d.factor = min(MAX_DETAIL_FACTOR, d.factor * 1.5)
                d.turdsize = 0
                x0, y0 = min(d.x, box.x), min(d.y, box.y)
                x1, y1 = max(d.x + d.w, box.x + box.w), max(d.y + d.h, box.y + box.h)
                d.x, d.y, d.w, d.h = x0, y0, x1 - x0, y1 - y0
        else:
            out.append(box)
    return _fit_budget(_merge(out))


# ── tracing ───────────────────────────────────────────────────────────────────

@dataclass
class _Crop:
    region: DetailRegion
    labels: np.ndarray
    x0: int
    y0: int
    sx: float
    sy: float


def _crop_labels(rgba: np.ndarray, inp: SmartInput, r: DetailRegion) -> _Crop:
    h, w = rgba.shape[:2]
    x0, y0 = max(0, r.x - DETAIL_MARGIN), max(0, r.y - DETAIL_MARGIN)
    x1, y1 = min(w, r.x + r.w + DETAIL_MARGIN), min(h, r.y + r.h + DETAIL_MARGIN)
    crop = rgba[y0:y1, x0:x1]
    nw, nh = max(1, round((x1 - x0) * r.factor)), max(1, round((y1 - y0) * r.factor))
    rgb = cv2.resize(np.ascontiguousarray(crop[:, :, :3]), (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    if inp.transparent and crop.shape[2] == 4:
        opaque = cv2.resize(np.ascontiguousarray(crop[:, :, 3]), (nw, nh), interpolation=cv2.INTER_LINEAR) >= 128
    else:
        opaque = np.ones((nh, nw), bool)
    up = inp.upscale * r.factor
    labels = assign_labels(rgb, opaque, inp.palette.colors_lab, up)
    labels = refine_labels(labels, up)
    sx, sy = (x1 - x0) / nw, (y1 - y0) / nh
    if inp.palette.gradients:
        # Gradient regions are shapes found on the whole image, not colours a
        # crop can re-derive (nearest colour would band them again): inside
        # them, and wherever the crop picked a gradient region's mean colour,
        # take the global label map.
        keys = np.array(sorted(inp.palette.gradients))
        gy = np.clip(((np.arange(nh) + 0.5) * sy + y0).astype(int), 0, h - 1)
        gx = np.clip(((np.arange(nw) + 0.5) * sx + x0).astype(int), 0, w - 1)
        gl = inp.palette.labels[np.ix_(gy, gx)]
        use = np.isin(gl, keys) | np.isin(labels, keys)
        labels[use] = gl[use]
    if inp.text_boxes:
        labels = unify_text_colours(labels, inp.palette.colors_lab, [b.bbox for b in inp.text_boxes],
                                    offset=(x0, y0), scale=(sx, sy))
    return _Crop(r, labels, x0, y0, sx, sy)


def _paths_xml(groups, prefix: str | None) -> list[str]:
    out = []
    for transform, ds in groups:
        chain = " ".join(t for t in (prefix, transform) if t)
        t_attr = f' transform="{chain}"' if chain else ""
        out.append(f'<path{t_attr} d="{" ".join(ds)}"/>')
    return out


PULL_BACK_PX = 2.0          # + 1 source px: how far a layer stays back from an edge it does not own


def layer_mask(labels: np.ndarray, i: int, px_scale: float = 1.0) -> np.ndarray:
    """
    Stacked mask of colour i: its own pixels plus the colours painted above it,
    so neighbouring colours overlap and never leave a seam — but NOT up to an
    edge that a higher colour owns against what lies UNDER layer i (a lower
    colour or the transparent background, labels < i). Such an edge must be
    drawn by its owner alone: a layer that also reached it would show its
    separately fitted copy of the edge peeking out, and even a perfectly
    coincident copy bleeds through the anti-aliased edge pixels (a yellow line
    along a black outline on a transparent background, an orange line between
    a white box and the red under it).

    A higher-colour pixel is dropped from layer i when it lies within
    PULL_BACK_PX + 1 source px of the area under layer i AND closer to that
    area than to colour i's own pixels; in a thin top stroke layer i thus still
    reaches under the half next to its own area. The colour under the edge is
    painted by its own (lower) layer, which keeps the pixels next to it.
    """
    stacked = labels >= i
    under = labels < i
    higher = labels > i
    if not under.any() or not higher.any():
        return stacked
    pull = PULL_BACK_PX + px_scale
    d_under = cv2.distanceTransform((~under).astype(np.uint8), cv2.DIST_L2, 5)
    near = higher & (d_under <= pull)
    if not near.any():
        return stacked
    own = labels == i
    d_own = (cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 5) if own.any()
             else np.full(labels.shape, np.inf, np.float32))
    return stacked & ~(near & (d_own > d_under))


def _trace_mask(mask: np.ndarray, turdsize: int, corner_tol: float, prefix: str | None, *,
                alphamax: float = POTRACE_ALPHAMAX,
                opttolerance: float = POTRACE_OPTTOLERANCE,
                px_scale: float = 1.0) -> tuple[list[str], dict]:
    """px_scale: mask pixels per SOURCE pixel (sets the outline-fitting tolerance)."""
    stats = {"primitives": 0, "kinds": {}}
    parts: list[str] = []
    rest = mask
    if USE_PRIMITIVES:
        prims, rest = extract_primitives(mask, corner_tol, px_scale=px_scale)
        for p in prims:
            parts += _paths_xml([(None, [p.d])], prefix)
            stats["kinds"][p.kind] = stats["kinds"].get(p.kind, 0) + 1
        stats["primitives"] = len(prims)
    parts += _paths_xml(trace_mask_array(rest, turdsize, alphamax=alphamax,
                                         opttolerance=opttolerance), prefix)
    return parts, stats


def _target_labels(inp: SmartInput, crops: list[_Crop]) -> np.ndarray:
    """
    The label map that was actually traced: the working-resolution labels with
    every detail region replaced by its high-resolution labels (sampled back to
    working resolution). The critic compares against this, so it measures
    tracing fidelity rather than resolution differences.
    """
    target = inp.palette.labels.copy()
    for c in crops:
        r = c.region
        ys = ((np.arange(r.y, r.y + r.h) + 0.5 - c.y0) / c.sy).astype(int)
        xs = ((np.arange(r.x, r.x + r.w) + 0.5 - c.x0) / c.sx).astype(int)
        ys = np.clip(ys, 0, c.labels.shape[0] - 1)
        xs = np.clip(xs, 0, c.labels.shape[1] - 1)
        target[r.y:r.y + r.h, r.x:r.x + r.w] = c.labels[np.ix_(ys, xs)]
    return target


def trace(inp: SmartInput, svg_path: str, details: list[DetailRegion]) -> dict:
    """Trace the label map (with detail crops) and write a layered SVG."""
    labels = inp.palette.labels
    h, w = labels.shape
    with Image.open(inp.work_png) as im:
        rgba = np.asarray(im.convert("RGBA"))
    corner_tol = 0.75 + 0.5 * edge_sigma(inp.upscale)

    cut = np.zeros((h, w), bool)
    for d in details:
        cut[d.y:d.y + d.h, d.x:d.x + d.w] = True
    crops = [_crop_labels(rgba, inp, d) for d in details]

    stats = {"primitives": 0, "kinds": {}, "detail_regions": len(details),
             "target": _target_labels(inp, crops) if crops else inp.palette.labels}
    segments = []
    for i, colour in enumerate(inp.palette.colors_rgb):
        parts: list[str] = []
        if i == 0 and not inp.transparent:
            parts.append(f'<path d="M0,0 H{w} V{h} H0 Z"/>')   # painted as the background rect
        else:
            mask = layer_mask(labels, i, inp.upscale) & ~cut
            p, s = _trace_mask(mask, POTRACE_TURDSIZE, corner_tol, None, px_scale=inp.upscale)
            parts += p
            stats["primitives"] += s["primitives"]
            for k, v in s["kinds"].items():
                stats["kinds"][k] = stats["kinds"].get(k, 0) + v
        for c in crops:
            if i == 0 and not inp.transparent:
                continue
            cmask = layer_mask(c.labels, i, inp.upscale / c.sx)
            if not cmask.any():
                continue
            prefix = f"translate({c.x0},{c.y0}) scale({c.sx:.6g},{c.sy:.6g})"
            # Text crops get tighter curve fitting to keep terminals and counters
            # crisp; the regular global trace retains the default smoother profile.
            is_text = "text" in c.region.reason.split("+")
            p, s = _trace_mask(cmask, c.region.turdsize, corner_tol, prefix,
                               alphamax=0.75 if is_text else POTRACE_ALPHAMAX,
                               opttolerance=0.10 if is_text else POTRACE_OPTTOLERANCE,
                               px_scale=inp.upscale / c.sx)
            parts += p
            stats["primitives"] += s["primitives"]
            for k, v in s["kinds"].items():
                stats["kinds"][k] = stats["kinds"].get(k, 0) + v
        if not parts:
            continue
        segments.append({
            "traced_svg": f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{"".join(parts)}</svg>',
            "color": tuple(int(v) for v in colour),
            "gradient": inp.palette.gradients.get(i),
        })
    if not segments:
        raise RuntimeError("smart engine: nothing to trace")
    compose_svg(segments, svg_path, width=w, height=h, background_rect=not inp.transparent, quiet=True,
                merge_tolerance=0)
    return stats


# ── verify + repair loop ──────────────────────────────────────────────────────

def run(inp: SmartInput, svg_path: str, *, verify: bool = True, max_rounds: int = 2,
        vlm_review: bool = False, render_png: str | None = None) -> SmartResult:
    from pipeline import quality

    details = plan_details(inp)
    if details:
        print(f"      Plan: {len(details)} detail region(s) traced at higher resolution "
              f"(small text: x{min(d.factor for d in details):.1f}-x{max(d.factor for d in details):.1f})")
    if not verify:
        stats = trace(inp, svg_path, details)
        print(f"      Traced: {stats['primitives']} exact primitives {stats['kinds'] or ''}")
        return SmartResult(None, details, [])

    with Image.open(inp.work_png) as im:
        source_rgb = np.asarray(im.convert("RGB"))
    candidate = str(Path(svg_path).with_suffix(".candidate.svg"))
    best = None
    best_details = details
    rounds = []
    reviewed = False
    try:
        for rnd in range(max_rounds + 1):
            stats = trace(inp, candidate, details)
            rep = quality.evaluate(candidate, stats["target"], inp.palette.colors_lab,
                                   source_rgb=source_rgb, text_boxes=inp.text_boxes, render_png=render_png,
                                   source_px=inp.upscale, gradients=inp.palette.gradients)
            label = "initial" if rnd == 0 else f"repair {rnd}"
            print(f"      [{label}] {rep.summary()} | {stats['primitives']} primitives, "
                  f"{len(details)} detail regions")
            rounds.append({"round": rnd, "score": round(rep.score, 2), "details": len(details),
                           "metrics": rep.metrics})
            improved = best is None or rep.score > best.score
            if improved:
                shutil.copyfile(candidate, svg_path)
                best, best_details = rep, details
            if rnd == max_rounds or (rnd > 0 and not improved):
                break   # repairs stopped helping: keep the best result
            issues = [i for i in rep.repairable() if worth_repairing(i, inp.upscale)]
            if vlm_review and not reviewed and render_png:
                from pipeline.review import review
                reviewed = True
                extra = review(inp.work_png, render_png, rep)
                if extra:
                    print(f"      [vlm-review] {len(extra)} issue(s): "
                          + "; ".join(i.detail for i in extra[:3]))
                rep.issues.extend(extra)
                issues = issues + extra
            if not issues:
                break
            new = escalate(details, issues, inp.palette.labels.shape)
            if sorted(d.key() for d in new) == sorted(d.key() for d in details):
                break
            details = new
    finally:
        Path(candidate).unlink(missing_ok=True)
    return SmartResult(best, best_details, rounds)
