"""
Linear and radial gradient fills for shaded regions.

Many logos are flat shapes with a smooth shading: an app icon whose red fades
from light at the top to dark at the bottom (linear), or a glow spreading from
one corner (radial — the Instagram icon). One flat colour per shape posterizes
that shading; tracing it as a continuous-tone image turns it into a dozen flat
bands with stepped edges. Here a region's colours are fitted as a function of
position (the approach of Chakraborty et al., "Image Vectorization via
Gradient Reconstruction", Eurographics 2025: solid, linear or radial per
region, whichever is simplest and fits):

  linear   least squares colour = c0 + x*gx + y*gy (sRGB, per channel) on the
           region's core pixels; the direction is the dominant singular vector
           of [gx; gy] (an SVG linear gradient varies along one direction);
  radial   colour as a function of the distance to a centre; the centre is
           searched on a coarse grid around (and beyond) the region and
           refined (a glow often starts outside the shape, at a corner);
  stops    colours are sampled in bins along the gradient parameter (so
           non-linear ramps are followed) and stops a straight interpolation
           already explains are dropped.

A region gets a gradient only when the shading is real (its stops differ by
at least MIN_RANGE_DE), a flat colour does NOT already explain it (fewer than
MIN_FIT of its core pixels within FIT_DELTA_E of the flat colour) and the
model does (at least MIN_FIT of them within FIT_DELTA_E of the gradient).
Radial is chosen over linear only when clearly better (RADIAL_GAIN). The SVG
uses gradientUnits="userSpaceOnUse" in working-pixel coordinates (svg_def).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

MIN_RANGE_DE = 6.0       # first-to-last stop difference below this: a flat colour is enough
FIT_DELTA_E = 4.0        # a core pixel "fits" the model this close (same as palette._FIT_DELTA_E)
MIN_FIT = 0.9            # share of core pixels that must fit
MIN_CORE_PX = 400        # regions with fewer core pixels keep a flat colour
CORE_ERODE_PX = 2        # core = region eroded by this (anti-aliased edges are not shading)
N_BINS = 12
MAX_SAMPLES = 40_000
SEARCH_SAMPLES = 6_000   # pixels used while searching a radial centre
STOP_SIMPLIFY_DE = 1.0   # interior stop dropped if linear interpolation is this close
# A shading runs one way: the colour distance travelled through the stops may
# exceed the first-to-last difference by at most this factor. Two inks that
# merely alternate across the region (black lettering, dark-navy figures in
# one colour class) give a back-and-forth profile, not a gradient. A radial
# glow through several hues (yellow -> orange -> magenta -> purple) curves in
# colour space, hence its larger allowance.
MAX_TRAVEL = 1.5
MAX_TRAVEL_RADIAL = 2.0
RADIAL_GAIN = 0.5        # radial must beat linear by this much mean dE (it has 1 more parameter)
# A shading changes gradually: no stretch between two stops may change colour
# more than this many times faster than the average (span / full length). Two
# flat inks in one colour class (the dark overlap of PayPal's two P's inside
# its dark blue) fit a "gradient" that is flat, jumps, and is flat again.
MAX_STEEPNESS = 4.0


@dataclass
class Gradient:
    x1: float
    y1: float
    x2: float
    y2: float
    stops: list[tuple[float, tuple[int, int, int]]]   # (offset 0..1, sRGB)
    kind: str = "linear"                               # linear | radial
    cx: float = 0.0                                    # radial: centre and radius
    cy: float = 0.0
    r: float = 0.0

    def svg_def(self, gid: str, transform: str | None = None) -> str:
        """
        <linearGradient>/<radialGradient> in working-pixel (viewBox)
        coordinates. userSpaceOnUse coordinates are interpreted in the user
        space of the element that is painted, including its own transform —
        pass that transform and the gradient is mapped back by its inverse.
        """
        gt = ""
        if transform:
            inv = invert_affine(parse_transform(transform))
            gt = ' gradientTransform="matrix({:.8g} {:.8g} {:.8g} {:.8g} {:.8g} {:.8g})"'.format(*inv)
        stops = "".join(f'<stop offset="{o:.4f}" stop-color="#{r:02x}{g:02x}{b:02x}"/>'
                        for o, (r, g, b) in self.stops)
        if self.kind == "radial":
            return (f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" cx="{self.cx:.2f}" '
                    f'cy="{self.cy:.2f}" r="{self.r:.2f}"{gt}>{stops}</radialGradient>')
        return (f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{self.x1:.2f}" '
                f'y1="{self.y1:.2f}" x2="{self.x2:.2f}" y2="{self.y2:.2f}"{gt}>{stops}</linearGradient>')

    def param(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Gradient parameter (0 at the first stop's end, 1 at the last) per point, unclipped."""
        if self.kind == "radial":
            return np.hypot(xs - self.cx, ys - self.cy) / max(self.r, 1e-9)
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        return ((xs - self.x1) * dx + (ys - self.y1) * dy) / max(dx * dx + dy * dy, 1e-9)

    def evaluate(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """sRGB colour (float, N x 3) the gradient paints at each point (SVG pad spread)."""
        t = np.clip(self.param(np.asarray(xs, np.float64), np.asarray(ys, np.float64)), 0.0, 1.0)
        offs = np.array([s[0] for s in self.stops])
        cols = np.array([s[1] for s in self.stops], np.float64)
        return np.stack([np.interp(t, offs, cols[:, c]) for c in range(3)], axis=1)

    def mean_rgb(self) -> tuple[int, int, int]:
        c = np.mean([s[1] for s in self.stops], axis=0)
        return tuple(int(round(v)) for v in c)


# ── SVG transform helpers ─────────────────────────────────────────────────────

def parse_transform(t: str) -> tuple[float, ...]:
    """SVG transform list (translate / scale / matrix) -> affine (a b c d e f)."""
    m = np.eye(3)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", t):
        v = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", args)]
        if name == "translate":
            step = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0.0], [0, 0, 1]])
        elif name == "scale":
            sx = v[0]
            sy = v[1] if len(v) > 1 else sx
            step = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]])
        elif name == "matrix":
            a, b, c, d, e, f = v
            step = np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        else:
            raise ValueError(f"unsupported transform {name}")
        m = m @ step
    return (m[0, 0], m[1, 0], m[0, 1], m[1, 1], m[0, 2], m[1, 2])


def invert_affine(a: tuple[float, ...]) -> tuple[float, ...]:
    m = np.array([[a[0], a[2], a[4]], [a[1], a[3], a[5]], [0, 0, 1]])
    i = np.linalg.inv(m)
    return (i[0, 0], i[1, 0], i[0, 1], i[1, 1], i[0, 2], i[1, 2])


# ── fitting ───────────────────────────────────────────────────────────────────

def _lab(rgb: np.ndarray) -> np.ndarray:
    from pipeline.palette import _rgb_f_to_lab
    return _rgb_f_to_lab(np.asarray(rgb, np.float64))


def _de(lab_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab_a - _lab(rgb_b), axis=1)


def _interp(t: np.ndarray, offs: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t, offs, cols[:, c]) for c in range(3)], axis=1)


def _simplify(offs: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = list(range(len(offs)))
    changed = True
    while changed and len(keep) > 2:
        changed = False
        best, best_err = None, STOP_SIMPLIFY_DE
        for j in range(1, len(keep) - 1):
            a, b, c = keep[j - 1], keep[j], keep[j + 1]
            w = (offs[b] - offs[a]) / max(offs[c] - offs[a], 1e-9)
            mid = cols[a] + w * (cols[c] - cols[a])
            err = float(np.linalg.norm(_lab(mid[None]) - _lab(cols[b][None])))
            if err < best_err:
                best, best_err = j, err
        if best is not None:
            keep.pop(best)
            changed = True
    return offs[keep], cols[keep]


def _profile(t: np.ndarray, c_rgb: np.ndarray, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Median colour per bin of the parameter t over [t0, t1] -> (offsets in 0..1, colours)."""
    if t1 - t0 < 1e-9:
        return None
    edges = np.linspace(t0, t1, N_BINS + 1)
    idx = np.clip(np.digitize(t, edges) - 1, 0, N_BINS - 1)
    offs, cols = [], []
    for b in range(N_BINS):
        sel = idx == b
        if sel.sum() < 10:
            continue
        offs.append((float(np.median(t[sel])) - t0) / (t1 - t0))
        cols.append(np.median(c_rgb[sel], axis=0))
    if len(offs) < 2:
        return None
    return np.array(offs), np.array(cols)


def _linear(xs, ys, c_rgb, c_lab, rx, ry):
    X = np.stack([np.ones(len(xs)), xs, ys], axis=1).astype(np.float64)
    B, *_ = np.linalg.lstsq(X, c_rgb, rcond=None)
    U, S, _ = np.linalg.svd(B[1:3, :], full_matrices=False)
    if S[0] < 1e-6:
        return None
    d = U[:, 0] / np.linalg.norm(U[:, 0])
    t = xs * d[0] + ys * d[1]
    t_all = rx * d[0] + ry * d[1]
    t0, t1 = float(t_all.min()), float(t_all.max())
    if t1 - t0 < 4:
        return None
    prof = _profile(t, c_rgb, t0, t1)
    if prof is None:
        return None
    offs, cols = prof
    err = _de(c_lab, _interp((t - t0) / (t1 - t0), offs, cols))
    offs, cols = _simplify(offs, cols)
    # The gradient vector runs between the end stops (their offsets become 0 and 1).
    p0, p1 = t0 + offs[0] * (t1 - t0), t0 + offs[-1] * (t1 - t0)
    offs = (offs - offs[0]) / max(offs[-1] - offs[0], 1e-9)
    cx, cy = float(rx.mean()), float(ry.mean())
    tc = cx * d[0] + cy * d[1]
    g = Gradient(cx + (p0 - tc) * d[0], cy + (p0 - tc) * d[1], cx + (p1 - tc) * d[0], cy + (p1 - tc) * d[1],
                 _stops(offs, cols))
    return g, err, cols


def _radial_err(xs, ys, c_rgb, c_lab, cx, cy, r_max):
    t = np.hypot(xs - cx, ys - cy)
    prof = _profile(t, c_rgb, 0.0, r_max)
    if prof is None:
        return None
    offs, cols = prof
    return _de(c_lab, _interp(t / r_max, offs, cols)), offs, cols


def _radial(xs, ys, c_rgb, c_lab, rx, ry):
    x0, x1, y0, y1 = float(rx.min()), float(rx.max()), float(ry.min()), float(ry.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if len(xs) > SEARCH_SAMPLES:
        sel = np.random.default_rng(1).choice(len(xs), SEARCH_SAMPLES, replace=False)
        sx, sy, srgb, slab = xs[sel], ys[sel], c_rgb[sel], c_lab[sel]
    else:
        sx, sy, srgb, slab = xs, ys, c_rgb, c_lab

    def r_max(cx, cy):
        return float(np.hypot(np.maximum(np.abs(rx - cx), 0), np.abs(ry - cy)).max())

    best = None
    cands = [(cx, cy) for cx in np.linspace(x0 - 0.5 * bw, x1 + 0.5 * bw, 9)
             for cy in np.linspace(y0 - 0.5 * bh, y1 + 0.5 * bh, 9)]
    step_x, step_y = bw / 8, bh / 8
    for _ in range(4):
        for cx, cy in cands:
            res = _radial_err(sx, sy, srgb, slab, cx, cy, r_max(cx, cy))
            if res is not None and (best is None or res[0].mean() < best[0]):
                best = (float(res[0].mean()), cx, cy)
        if best is None:
            return None
        _, bx, by = best
        cands = [(bx + i * step_x, by + j * step_y) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        step_x, step_y = step_x / 2, step_y / 2
    _, cx, cy = best
    rm = r_max(cx, cy)
    res = _radial_err(xs, ys, c_rgb, c_lab, cx, cy, rm)
    if res is None:
        return None
    err, offs, cols = res
    offs, cols = _simplify(offs, cols)
    return Gradient(cx, cy, cx + rm, cy, _stops(offs, cols), kind="radial", cx=cx, cy=cy, r=rm), err, cols


def _stops(offs, cols):
    return [(float(o), tuple(int(round(v)) for v in np.clip(c, 0, 255))) for o, c in zip(offs, cols)]


def fit_gradient(rgb: np.ndarray, lab: np.ndarray, region: np.ndarray, flat: np.ndarray,
                 flat_lab: np.ndarray, radial: bool = True, fit_delta: float = FIT_DELTA_E,
                 min_fit: float = MIN_FIT, flat_check: bool = True,
                 max_travel: float | None = None) -> tuple[Gradient | None, float, float]:
    """
    Fit a linear or radial gradient to `region` (bool mask). rgb/lab: the image;
    flat: pixels in flat (non-edge) areas; flat_lab: the region's flat colour.
    A core pixel fits within `fit_delta`; `min_fit` of them must (a merged
    gradient region replaces bands that are off by up to half a band, so it
    is judged more loosely than one palette colour). flat_check=False skips
    the comparison with a single flat colour (the caller compares with the
    bands the gradient would replace). max_travel overrides the back-and-forth
    limit (a merged region has only soft borders: a metal cup's dark-light-dark
    profile is real there, while two alternating inks cannot occur).
    Returns (gradient or None, fit share with the gradient, fit share flat).
    """
    k = np.ones((2 * CORE_ERODE_PX + 1,) * 2, np.uint8)
    core = cv2.erode(region.astype(np.uint8), k).astype(bool) & flat
    ys, xs = np.nonzero(core)
    if len(ys) < MIN_CORE_PX:
        return None, 0.0, 0.0
    if len(ys) > MAX_SAMPLES:
        sel = np.random.default_rng(0).choice(len(ys), MAX_SAMPLES, replace=False)
        ys, xs = ys[sel], xs[sel]
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    c_rgb = rgb[ys.astype(int), xs.astype(int)].astype(np.float64)
    c_lab = lab[ys.astype(int), xs.astype(int)].astype(np.float64)
    fit_flat = float(np.mean(np.linalg.norm(c_lab - flat_lab[None], axis=1) <= fit_delta))
    if flat_check and fit_flat >= min_fit:
        return None, fit_flat, fit_flat
    ry, rx = np.nonzero(region)
    rx, ry = rx.astype(np.float64), ry.astype(np.float64)

    lin = _linear(xs, ys, c_rgb, c_lab, rx, ry)
    rad = _radial(xs, ys, c_rgb, c_lab, rx, ry) if radial else None
    valid = []
    for fit, limit in ((lin, MAX_TRAVEL), (rad, MAX_TRAVEL_RADIAL)):
        if fit is None:
            continue
        g, err, cols = fit
        fit_grad = float(np.mean(err <= fit_delta))
        if _plausible(g, cols, max_travel if max_travel is not None else limit) and fit_grad >= min_fit                 and not (flat_check and fit_grad <= fit_flat):
            valid.append((g, fit_grad, float(err.mean())))
    if not valid:
        return None, 0.0, fit_flat
    # Linear unless radial is clearly better (it has one more free parameter).
    valid.sort(key=lambda v: v[2] - (RADIAL_GAIN if v[0].kind == "linear" else 0.0))
    g, fit_grad, _ = valid[0]
    return g, fit_grad, fit_flat


def _plausible(g: Gradient, cols: np.ndarray, max_travel: float) -> bool:
    """A real shading: a visible range, no back-and-forth (unless allowed), no steps."""
    stop_lab = _lab(cols)
    span = float(np.linalg.norm(stop_lab[-1] - stop_lab[0]))
    extent = max(span, float(np.linalg.norm(stop_lab.max(0) - stop_lab.min(0))))
    travel = float(np.linalg.norm(np.diff(stop_lab, axis=0), axis=1).sum())
    if g.kind == "radial":
        span = extent
    return (extent >= MIN_RANGE_DE and travel <= max_travel * max(span, 1e-9)
            and _steepness(g, stop_lab, extent) <= MAX_STEEPNESS)


def _steepness(g: Gradient, stop_lab: np.ndarray, span: float) -> float:
    """Largest rate of colour change between two stops, relative to span over the full length."""
    offs = np.array([s[0] for s in g.stops])
    if len(offs) < 3 or span <= 0:
        return 1.0
    length = max(offs[-1] - offs[0], 1e-9)
    seg = np.linalg.norm(np.diff(stop_lab, axis=0), axis=1)
    doff = np.maximum(np.diff(offs), 1e-3)
    return float(((seg / span) / (doff / length)).max())
