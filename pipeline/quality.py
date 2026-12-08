"""
Objective quality checks for a traced SVG — the agent's critic.

The SVG is rendered (Inkscape), every rendered pixel is mapped back to the
nearest palette colour, and the result is compared with the label map that
was traced:

  pixel_accuracy   share of pixels with the right colour
  mean_iou         mean per-colour intersection-over-union
  edge_error_px    symmetric mean distance between source and rendered edges
  boundary_f1      symmetric edge agreement within a small pixel tolerance
  missing          source regions (letters, dots, shapes) absent from the render
  distorted        regions present but badly reproduced
  lost_holes       counters / holes that were filled in (the inside of an 'e')
  text_mismatch    words whose OCR reading differs between source and render

Every failure is an Issue with a location, so the repair loop can fix that
area instead of guessing global parameters.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.imaging import ALPHA_THRESHOLD

MIN_REGION_PX = 12          # smaller regions are below what the tracer guarantees
MIN_HOLE_PX = 6             # holes at least this big must survive
MISSING_COVERAGE = 0.5      # region coverage below this = missing
DISTORTED_COVERAGE = 0.8    # ... below this (and >= 100 px) = distorted
TEXT_MIN_SIMILARITY = 0.75
MAX_TEXT_CHECKS = 40
MAX_ISSUES_PER_KIND = 60


@dataclass
class Issue:
    kind: str                      # missing | distorted | lost_hole | text_mismatch | vlm
    bbox: tuple[int, int, int, int]
    severity: str                  # high | medium | low
    detail: str = ""
    label: int | None = None
    area: int = 0                  # region size in px (0 = unknown / not a region)

    def as_dict(self) -> dict:
        return {"kind": self.kind, "bbox": list(self.bbox), "severity": self.severity,
                "detail": self.detail, "label": self.label, "area": self.area}


@dataclass
class QualityReport:
    score: float
    metrics: dict
    issues: list[Issue] = field(default_factory=list)

    def repairable(self) -> list[Issue]:
        order = {"high": 0, "medium": 1, "low": 2}
        return sorted((i for i in self.issues if i.severity in ("high", "medium")),
                      key=lambda i: (order[i.severity], -(i.bbox[2] * i.bbox[3])))

    def summary(self) -> str:
        m = self.metrics
        parts = [f"score {self.score:.1f}", f"accuracy {m.get('pixel_accuracy', 0) * 100:.2f}%",
                 f"edge error {m.get('edge_error_px', 0):.2f}px",
                 f"boundary F1 {m.get('boundary_f1', 0):.3f}"]
        for key in ("missing", "distorted", "lost_holes", "text_mismatch"):
            if m.get(key):
                parts.append(f"{key.replace('_', ' ')} {m[key]}")
        if m.get("text_checked"):
            parts.append(f"text ok {m['text_checked'] - m.get('text_mismatch', 0)}/{m['text_checked']}")
        if "source_delta_e" in m:
            parts.append(f"vs source dE {m['source_delta_e']:.2f}")
        if "wobble_p95" in m:
            parts.append(f"wobble {m['wobble_p95']:.3f}px")
        if "edge_fringe_pct" in m:
            parts.append(f"edge fringe {m['edge_fringe_pct']:.1f}%")
        if "inner_fringe_pct" in m:
            parts.append(f"inner fringe {m['inner_fringe_pct']:.1f}%")
        return ", ".join(parts)

    def as_dict(self) -> dict:
        return {"score": round(self.score, 2), "metrics": self.metrics,
                "issues": [i.as_dict() for i in self.issues]}


# ── rendering ─────────────────────────────────────────────────────────────────

def render_svg(svg_path: str, width: int, height: int, out_png: str | None = None) -> np.ndarray:
    """Render an SVG to an RGBA array of exactly width x height (Inkscape)."""
    from pipeline.vectorize import _inkscape

    tmp = None
    if out_png is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        out_png = tmp.name
    try:
        result = subprocess.run(
            [_inkscape(), str(svg_path), "--export-type=png", f"--export-filename={out_png}",
             f"--export-width={width}", f"--export-height={height}", "--export-background-opacity=0"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0 or not Path(out_png).exists():
            raise RuntimeError(f"Inkscape render failed: {result.stderr.strip()[:200]}")
        with Image.open(out_png) as im:
            rgba = np.asarray(im.convert("RGBA").resize((width, height), Image.NEAREST)
                              if im.size != (width, height) else im.convert("RGBA"))
        return rgba
    finally:
        if tmp is not None:
            Path(tmp.name).unlink(missing_ok=True)


def labels_from_render(rgba: np.ndarray, colors_lab: np.ndarray) -> np.ndarray:
    """Nearest palette colour per rendered pixel; transparent pixels = -1."""
    from pipeline.palette import _nearest, rgb_to_lab

    h, w = rgba.shape[:2]
    out = np.full((h, w), -1, np.int16)
    opaque = rgba[:, :, 3] >= ALPHA_THRESHOLD
    if opaque.any():
        lab = rgb_to_lab(np.ascontiguousarray(rgba[:, :, :3]))[opaque].astype(np.float32)
        out[opaque], _ = _nearest(lab, np.asarray(colors_lab, np.float32))
    return out


# ── checks ────────────────────────────────────────────────────────────────────

def _boundaries(labels: np.ndarray) -> np.ndarray:
    b = np.zeros(labels.shape, bool)
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return b


def _boundary_checks(target: np.ndarray, render: np.ndarray, issues: list[Issue], metrics: dict,
                     tolerance: float = 1.5) -> None:
    """Measure missing and extra edges, and locate substantial local errors."""
    target_edges, render_edges = _boundaries(target), _boundaries(render)
    if not target_edges.any() and not render_edges.any():
        metrics.update(edge_error_px=0.0, boundary_f1=1.0)
        return
    if not target_edges.any() or not render_edges.any():
        metrics.update(edge_error_px=10.0, boundary_f1=0.0)
        return

    dist_to_render = cv2.distanceTransform((~render_edges).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_target = cv2.distanceTransform((~target_edges).astype(np.uint8), cv2.DIST_L2, 3)
    forward, backward = dist_to_render[target_edges], dist_to_target[render_edges]
    precision = float(np.mean(backward <= tolerance))
    recall = float(np.mean(forward <= tolerance))
    metrics["boundary_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics["edge_error_px"] = float((np.clip(forward, 0, 10).mean()
                                      + np.clip(backward, 0, 10).mean()) / 2)

    # Cluster contour pixels without a nearby counterpart into local repair regions.
    errors = ((target_edges & (dist_to_render > tolerance + 0.5))
              | (render_edges & (dist_to_target > tolerance + 0.5)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(errors.astype(np.uint8), connectivity=8)
    found = []
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        bbox = tuple(int(v) for v in stats[component, :4])
        found.append(Issue("boundary_mismatch", bbox, "medium",
                           f"{area} contour pixels are more than {tolerance + 0.5:.1f}px from the reference",
                           area=area))
    found.sort(key=lambda issue: issue.area, reverse=True)
    issues.extend(found[:MAX_ISSUES_PER_KIND])


def _holes_per_component(mask: np.ndarray, comp: np.ndarray, n: int, min_hole: int) -> np.ndarray:
    holes = np.zeros(n, np.int32)
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return holes
    for i, h in enumerate(hierarchy[0]):
        if h[3] < 0:
            continue
        c = contours[i]
        if cv2.contourArea(c) + cv2.arcLength(c, True) / 2 + 1 < min_hole:
            continue
        px, py = contours[h[3]][0][0]
        cid = comp[py, px]
        if cid > 0:
            holes[cid] += 1
    return holes


def _region_checks(target: np.ndarray, render: np.ndarray, issues: list[Issue], metrics: dict) -> None:
    missing = distorted = lost = checked = 0
    found: dict[str, list[Issue]] = {"missing": [], "distorted": [], "lost_hole": []}
    for k in np.unique(target):
        if k < 0:
            continue
        mask_t = target == k
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask_t.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        mask_r = render == k
        area = stats[:, cv2.CC_STAT_AREA]
        cover = np.bincount(comp[mask_r], minlength=n) / np.maximum(area, 1)
        big = area >= MIN_REGION_PX
        big[0] = False
        checked += int(big.sum())
        for c in np.flatnonzero(big & (cover < DISTORTED_COVERAGE)):
            bbox = tuple(int(v) for v in stats[c, :4])
            if cover[c] < MISSING_COVERAGE:
                missing += 1
                found["missing"].append(Issue("missing", bbox, "high" if area[c] >= 200 else "medium",
                                              f"{int(area[c])} px region, {cover[c]:.0%} rendered", int(k),
                                              int(area[c])))
            elif area[c] >= 100:
                distorted += 1
                found["distorted"].append(Issue("distorted", bbox, "medium",
                                                f"{int(area[c])} px region, {cover[c]:.0%} rendered", int(k),
                                                int(area[c])))

        holes_t = _holes_per_component(mask_t, comp, n, MIN_HOLE_PX)
        with_holes = np.flatnonzero(holes_t > 0)
        if len(with_holes):
            n_r, comp_r = cv2.connectedComponents(mask_r.astype(np.uint8), connectivity=8)
            holes_r = _holes_per_component(mask_r, comp_r, n_r, 2)
            both = (comp > 0) & (comp_r > 0)
            pair = comp[both].astype(np.int64) * n_r + comp_r[both]
            codes, counts = np.unique(pair, return_counts=True)
            best_r = np.zeros(n, np.int64)
            best_n = np.zeros(n, np.int64)
            for code, cnt in zip(codes, counts):
                ct, cr = divmod(int(code), n_r)
                if cnt > best_n[ct]:
                    best_n[ct], best_r[ct] = cnt, cr
            for c in with_holes:
                got = holes_r[best_r[c]] if best_n[c] else 0
                if got < holes_t[c]:
                    lost += 1
                    found["lost_hole"].append(Issue("lost_hole", tuple(int(v) for v in stats[c, :4]), "medium",
                                                    f"{holes_t[c] - got} of {holes_t[c]} holes filled", int(k),
                                                    int(area[c])))
    for kind, lst in found.items():
        lst.sort(key=lambda i: -(i.bbox[2] * i.bbox[3]))
        issues.extend(lst[:MAX_ISSUES_PER_KIND])
    metrics.update(regions_checked=checked, missing=missing, distorted=distorted, lost_holes=lost)


def _text_checks(text_boxes, source_rgb: np.ndarray, render_rgba: np.ndarray,
                 issues: list[Issue], metrics: dict) -> None:
    from pipeline import textdetect

    if not text_boxes or not textdetect.available():
        return
    bg = np.full(render_rgba.shape[:2] + (3,), 255, np.uint8)
    alpha = render_rgba[:, :, 3:4].astype(np.float32) / 255.0
    render_rgb = (render_rgba[:, :, :3] * alpha + bg * (1 - alpha)).astype(np.uint8)
    h, w = source_rgb.shape[:2]
    checked = mismatch = 0
    for box in sorted(text_boxes, key=lambda b: -b.conf)[:MAX_TEXT_CHECKS]:
        pad = max(2, box.h // 6)
        x0, y0 = max(0, box.x - pad), max(0, box.y - pad)
        x1, y1 = min(w, box.x + box.w + pad), min(h, box.y + box.h + pad)
        got = textdetect.read_text(render_rgb[y0:y1, x0:x1], box.inverted)
        if textdetect.similarity(box.text, got) >= TEXT_MIN_SIMILARITY:
            checked += 1
            continue
        # Confirm the source reads correctly with the same reader; otherwise the
        # OCR, not the vector, is unreliable for this box.
        src = textdetect.read_text(source_rgb[y0:y1, x0:x1], box.inverted)
        if textdetect.similarity(box.text, src) < TEXT_MIN_SIMILARITY:
            continue
        checked += 1
        if textdetect.similarity(src, got) < TEXT_MIN_SIMILARITY:
            mismatch += 1
            issues.append(Issue("text_mismatch", (x0, y0, x1 - x0, y1 - y0), "high",
                                f"source reads {src!r}, vector reads {got!r}"))
    metrics.update(text_checked=checked, text_mismatch=mismatch)


def svg_complexity(svg_path: str) -> dict:
    text = Path(svg_path).read_text(encoding="utf-8")
    paths = len(re.findall(r"<(?:path|rect|circle|ellipse|polygon)\b", text))
    nodes = len(re.findall(r"[MLCQAHVSTZmlcqahvstz]", " ".join(re.findall(r'\bd="([^"]*)"', text))))
    return {"paths": paths, "nodes": nodes, "svg_kb": round(len(text.encode("utf-8")) / 1024, 1)}


def _source_fidelity(rgba: np.ndarray, source_rgb: np.ndarray, opaque: np.ndarray, metrics: dict) -> None:
    """
    Colour error of the render against the SOURCE pixels (not the label map):
    catches a vector that reshapes the artwork even when it matches the labels.
    source_delta_e = mean CIELAB dE over opaque pixels; source_bad_pct = share
    of opaque pixels off by more than 25 dE (a visibly wrong colour).
    """
    if source_rgb.shape[:2] != rgba.shape[:2] or not opaque.any():
        return
    from pipeline.palette import rgb_to_lab

    a = rgba[..., 3:4].astype(np.float32) / 255.0
    render = np.clip(rgba[..., :3].astype(np.float32) * a + 255.0 * (1 - a), 0, 255).astype(np.uint8)
    d = np.linalg.norm(rgb_to_lab(render)[opaque] - rgb_to_lab(np.ascontiguousarray(source_rgb[..., :3]))[opaque], axis=1)
    metrics["source_delta_e"] = round(float(d.mean()), 3)
    metrics["source_bad_pct"] = round(float((d > 25).mean() * 100), 3)


FRINGE_BAND_PX = 1.5        # outer edge band (working px) on both sides of the alpha boundary
FRINGE_MIN_ALPHA = 64       # rendered pixels fainter than this are too faint to judge
FRINGE_BAD_DELTA_E = 20.0   # an edge pixel this far off the colour inside it is a visible fringe


def edge_fringe(rgba: np.ndarray, source_rgb: np.ndarray, opaque: np.ndarray, source_px: float = 1.0) -> dict:
    """
    Colour fringe along the edge against a TRANSPARENT background: a lower
    layer peeking out past the top one, or blend colours (shape colour mixed
    with the white a transparent image was flattened onto) traced as a ring.

    Every rendered pixel with real coverage in a thin band around the source
    alpha boundary is compared (its un-premultiplied colour) with the source
    colour of the nearest pixel ~1 source px INSIDE the shape — the colour the
    edge should have. edge_fringe_de = mean CIELAB dE over the band,
    edge_fringe_pct = share of band pixels off by more than FRINGE_BAD_DELTA_E.
    Returns {} when the source has no transparency.
    """
    if opaque.all() or not opaque.any() or source_rgb.shape[:2] != rgba.shape[:2]:
        return {}
    from scipy.ndimage import distance_transform_edt
    from pipeline.palette import rgb_to_lab

    d_in = cv2.distanceTransform(opaque.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~opaque).astype(np.uint8), cv2.DIST_L2, 5)
    core = d_in >= max(2.0, source_px)
    if not core.any():
        return {}
    band = (((opaque & (d_in <= FRINGE_BAND_PX)) | (~opaque & (d_out <= FRINGE_BAND_PX)))
            & (rgba[:, :, 3] >= FRINGE_MIN_ALPHA))
    if not band.any():
        return {}
    _, (iy, ix) = distance_transform_edt(~core, return_indices=True)
    ys, xs = np.nonzero(band)
    ref = np.ascontiguousarray(source_rgb[iy[ys, xs], ix[ys, xs], :3])
    got_lab = rgb_to_lab(np.ascontiguousarray(rgba[ys, xs, :3])[None]).reshape(-1, 3)
    d = np.linalg.norm(got_lab - rgb_to_lab(ref[None]).reshape(-1, 3), axis=1)
    # An opaque source pixel that itself differs from the colour inside (the
    # anti-aliased rim of tiny text, a hairline outline) is matched, not a fringe.
    own = np.linalg.norm(got_lab - rgb_to_lab(np.ascontiguousarray(source_rgb[ys, xs, :3])[None]).reshape(-1, 3),
                         axis=1)
    bad = (d > FRINGE_BAD_DELTA_E) & ~(opaque[ys, xs] & (own <= FRINGE_BAD_DELTA_E))
    return {"edge_fringe_de": round(float(d.mean()), 3),
            "edge_fringe_pct": round(float(bad.mean() * 100), 3)}


def inner_fringe(rgba: np.ndarray, labels: np.ndarray, colors_lab: np.ndarray) -> dict:
    """
    Fringe on edges BETWEEN two colours: an anti-aliased pixel there must be
    a blend of the two side colours; a third colour (a layer between them in
    the stack bleeding through) is a visible line. inner_fringe_pct = share of
    pixels on either side of an internal edge more than FRINGE_BAD_DELTA_E
    from the blend of the two colours.
    """
    from pipeline.palette import _blend_fit, lab_to_rgb, rgb_to_lab

    h, w = labels.shape
    cols = lab_to_rgb(np.asarray(colors_lab, np.float32).reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float64)
    res_all = []
    for dy, dx in ((0, 1), (1, 0)):
        a, b = labels[:h - dy, :w - dx], labels[dy:, dx:]
        ys, xs = np.nonzero((a != b) & (a >= 0) & (b >= 0))
        if not len(ys):
            continue
        ka, kb = a[ys, xs].astype(np.int64), b[ys, xs].astype(np.int64)
        pair = ka * len(cols) + kb
        for oy, ox in ((0, 0), (dy, dx)):
            px = rgba[ys + oy, xs + ox]
            seen = px[:, 3] >= FRINGE_MIN_ALPHA
            for code in np.unique(pair):
                sel = (pair == code) & seen
                if not sel.any():
                    continue
                p, q = divmod(int(code), len(cols))
                rgb = px[sel, :3]
                lab = rgb_to_lab(np.ascontiguousarray(rgb)[None]).reshape(-1, 3)
                res_all.append(_blend_fit(lab, rgb.astype(np.float64), cols[p], cols[q], 0.0, 1.0)[1])
    if not res_all:
        return {}
    res = np.concatenate(res_all)
    return {"inner_fringe_pct": round(float((res > FRINGE_BAD_DELTA_E).mean() * 100), 3)}


def measure_edge_fringe(svg_path: str, source_png: str, source_px: float = 1.0) -> dict:
    """edge_fringe for any SVG (e.g. the Inkscape engine) against its RGBA source image."""
    with Image.open(source_png) as im:
        src = np.asarray(im.convert("RGBA"))
    h, w = src.shape[:2]
    return edge_fringe(render_svg(svg_path, w, h), src[:, :, :3], src[:, :, 3] >= ALPHA_THRESHOLD, source_px)


GRADIENT_MATCH_DE = 8.0    # a rendered pixel this close to what its target region paints there is right


def _match_gradient_targets(render: np.ndarray, rgba: np.ndarray, target: np.ndarray,
                            colors_lab: np.ndarray, gradients: dict) -> np.ndarray:
    """
    With gradient fills, "nearest palette colour" is the wrong reading of a
    rendered pixel: a gradient sweeps through the colours of other regions
    (and gradient regions add near-duplicate mean colours). A pixel is
    assigned its target label when its colour is within GRADIENT_MATCH_DE of
    what that region paints there: the gradient's colour at that point, or
    the flat colour.
    """
    from pipeline.palette import _rgb_f_to_lab, rgb_to_lab

    ys, xs = np.nonzero((render != target) & (target >= 0) & (rgba[:, :, 3] >= ALPHA_THRESHOLD))
    if not len(ys):
        return render
    tk = target[ys, xs]
    expect = np.asarray(colors_lab, np.float64)[tk]
    for k, g in gradients.items():
        sel = tk == k
        if sel.any():
            expect[sel] = _rgb_f_to_lab(g.evaluate(xs[sel], ys[sel]))
    got = rgb_to_lab(np.ascontiguousarray(rgba[ys, xs, :3])[None]).reshape(-1, 3)
    ok = np.linalg.norm(got - expect, axis=1) <= GRADIENT_MATCH_DE
    out = render.copy()
    out[ys[ok], xs[ok]] = tk[ok]
    return out


def evaluate(svg_path: str, target_labels: np.ndarray, colors_lab: np.ndarray, *,
             source_rgb: np.ndarray | None = None, text_boxes=None,
             render_png: str | None = None, source_px: float = 1.0,
             gradients: dict | None = None) -> QualityReport:
    """
    Render svg_path at the label map's size and compare (see module docstring).
    source_px: working pixels per source pixel (wobble is reported in source px).
    gradients: colour index -> gradient fill (see _match_gradient_targets).
    """
    h, w = target_labels.shape
    rgba = render_svg(svg_path, w, h, render_png)
    render = labels_from_render(rgba, colors_lab)
    if gradients:
        render = _match_gradient_targets(render, rgba, target_labels, colors_lab, gradients)

    metrics: dict = {}
    issues: list[Issue] = []
    metrics["pixel_accuracy"] = float(np.mean(render == target_labels))
    ious = []
    for k in np.unique(target_labels):
        t, r = target_labels == k, render == k
        union = np.count_nonzero(t | r)
        if union:
            ious.append(np.count_nonzero(t & r) / union)
    metrics["mean_iou"] = float(np.mean(ious)) if ious else 1.0

    _boundary_checks(target_labels, render, issues, metrics)
    _region_checks(target_labels, render, issues, metrics)
    if source_rgb is not None:
        _text_checks(text_boxes, source_rgb, rgba, issues, metrics)
        _source_fidelity(rgba, source_rgb, target_labels >= 0, metrics)
        metrics.update(edge_fringe(rgba, source_rgb, target_labels >= 0, source_px))
    metrics.update(inner_fringe(rgba, target_labels, colors_lab))
    metrics.update(svg_complexity(svg_path))
    from pipeline.geometry_metrics import outline_wobble
    metrics.update(outline_wobble(Path(svg_path).read_text(encoding="utf-8"), source_px))
    for key in ("pixel_accuracy", "mean_iou", "edge_error_px", "boundary_f1"):
        metrics[key] = round(metrics[key], 4)

    high = sum(1 for i in issues if i.severity == "high")
    medium = sum(1 for i in issues if i.severity == "medium")
    # Saturating penalties: every issue lowers the score, none can dominate it.
    score = (85.0 * metrics["pixel_accuracy"] + 15.0 * metrics["boundary_f1"]
             - 20.0 * (1.0 - np.exp(-high / 5.0))
             - 10.0 * (1.0 - np.exp(-medium / 30.0)))
    return QualityReport(max(0.0, score), metrics, issues)
