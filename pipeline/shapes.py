"""
Geometric primitive fitting: exact polygons, circles and ellipses.

Potrace fits Bézier curves to everything, so a straight edge comes out
slightly wavy, a sharp corner slightly rounded, and a circle as four
approximate curves. For geometric artwork (outlined letters, bars, rings,
icon circles) the right answer is the primitive itself.

For every connected shape of a colour mask:
  1. Extract the outer contour and the contours of its holes.
  2. For each contour try
       - POLYGON: corner detection (Douglas-Peucker), a least-squares line per
         side (corner zones excluded), corners = intersections of adjacent
         lines; near-horizontal / vertical sides snapped exactly. Rejected
         when the outline is curved near a corner (rounded corners stay
         curves) or any side deviates from its line.
       - ELLIPSE / CIRCLE: least-squares ellipse; a circle when the axes match.
  3. ACCEPT the shape only if the rasterized primitives reproduce the mask
     (boundary error well below one pixel on average).
  4. Otherwise, for a shape that is large and mostly straight (lettering,
     bars, frames), fit an OUTLINE (pipeline.outline): straight lines, sharp
     corners and smooth curves with a tolerance of about one SOURCE pixel, so
     the serration of a poorly anti-aliased or JPEG source is not traced.
     Accepted when no part of the shape is lost (no difference thicker than
     about one source pixel). Everything else is left for Potrace.

Coordinates: mask pixel (x, y) covers [x, x+1] x [y, y+1] in SVG user units.
Contour points are pixel centres, which lie 0.5 px inside the true boundary;
fitted outlines are offset by 0.5 px accordingly.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pipeline import outline

MIN_PRIMITIVE_AREA = 120        # px — smaller shapes go to Potrace
MAX_POLYGON_VERTICES = 32
DP_TOLERANCE = 1.0              # corner detection (Douglas-Peucker epsilon), px
MIN_SIDE = 5.0                  # shorter DP sides are corner artefacts, px
LINE_TOLERANCE = 0.9            # max deviation of a side from its fitted line, px
SNAP_DEGREES = 1.5              # snap sides this close to horizontal / vertical
MIN_CORNER_TURN = 12.0          # degrees; flatter "corners" are merged away
MAX_ATTEMPTS = 4000             # components per mask
_SHIFT = 4                      # cv2 sub-pixel drawing precision (1/16 px)

# Outline fitting (lines + corners + curves) — measured on a JPEG logo, the
# serration of diagonal edges is 0.7-1.1 px (about 0.8 source px), so the
# tolerance is one source pixel. Small shapes (small text) and curve-dominated
# shapes stay with Potrace: at that scale noise and shape cannot be separated.
OUTLINE_TOL_SOURCE_PX = 1.0     # max deviation, in source pixels
OUTLINE_MIN_SIDE_SOURCE_PX = 40  # smallest bounding-box side, in source pixels (text
                                 # below ~40 px cap height stays with Potrace)
OUTLINE_MIN_LINE_SHARE = 0.5    # straight lines must make up this share of the outline
                                # (lettering is mostly straight; illustrations are not)
OUTLINE_MAX_THICKNESS = 1.0     # source px: a thicker difference to the mask is a lost feature
OUTLINE_MAX_MEAN_DEV = 0.3      # px: mean boundary deviation (XOR area per outline length).
                                # Removing serration moves edges ~0.15 px on average (max 0.27
                                # measured); more than this reshapes the art (thin line work).


@dataclass
class Primitive:
    kind: str          # "polygon" | "circle" | "ellipse" | "mixed"
    d: str             # SVG path data (absolute, user units)
    bbox: tuple[int, int, int, int]


# ── helpers ───────────────────────────────────────────────────────────────────

def _fmt(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _line_intersection(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-9:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / cross
    return np.array([p1[0] + t * d1[0], p1[1] + t * d1[1]])


# ── per-contour fitting (coordinates: pixel centres) ─────────────────────────

def _gather(pts: np.ndarray, a: int, b: int) -> np.ndarray:
    """Contour points from index a to b inclusive, wrapping around."""
    return pts[a:b + 1] if b >= a else np.vstack([pts[a:], pts[:b + 1]])


def _fit_polygon(pts: np.ndarray, is_hole: bool, corner_tol: float) -> np.ndarray | None:
    """
    Polygon with sharp corners for a contour of pixel centres, or None.

    Douglas-Peucker proposes vertices; sides shorter than MIN_SIDE are corner
    artefacts (rasterization blunts sharp tips, smoothing rounds corners) and
    are dropped — the corner is rebuilt by intersecting the two long sides
    around it. A long side must be straight (LINE_TOLERANCE) and the contour
    between two long sides must hug them (no visible rounding), otherwise the
    outline is a curve and stays with Potrace.
    Returns vertices on the TRUE boundary in SVG user units.
    """
    n = len(pts)
    if n < 8:
        return None
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2).astype(np.int32), DP_TOLERANCE, True).reshape(-1, 2)
    m = len(approx)
    if m < 3 or m > MAX_POLYGON_VERTICES:
        return None
    index = {}
    for i, (x, y) in enumerate(pts.astype(np.int32)):
        index.setdefault((int(x), int(y)), i)
    idx = sorted(index.get((int(x), int(y)), -1) for x, y in approx)
    if idx[0] < 0:
        return None

    sides = []
    for e in range(m):
        run = _gather(pts, idx[e], idx[(e + 1) % m])
        sides.append((e, run, float(np.linalg.norm(run[-1] - run[0]))))
    long_sides = [s for s in sides if s[2] >= MIN_SIDE]
    if len(long_sides) < 3:
        return None
    if sum(s[2] for s in long_sides) < 0.8 * sum(s[2] for s in sides):
        return None   # mostly short sides: a curve sampled by DP, not a polygon

    # Merge directly adjacent long sides that are nearly collinear (DP splits
    # long straight sides at pixel-staircase bumps). Entries: [first_e, last_e, run].
    segs = [[e, e, run] for e, run, _ in long_sides]

    def chord(run):
        v = run[-1] - run[0]
        return v / max(np.linalg.norm(v), 1e-9)

    merged = True
    while merged and len(segs) > 3:
        merged = False
        for j in range(len(segs)):
            a, b = segs[j], segs[(j + 1) % len(segs)]
            if (a[1] + 1) % m != b[0]:
                continue   # a dropped short side lies between them: a real corner zone
            if np.degrees(np.arccos(np.clip(np.dot(chord(a[2]), chord(b[2])), -1, 1))) < MIN_CORNER_TURN:
                a[1] = b[1]
                a[2] = np.vstack([a[2], b[2][1:]])
                segs.pop((j + 1) % len(segs))
                merged = True
                break
    if len(segs) < 3:
        return None

    trim = max(2.0, 2.0 * corner_tol)
    lines = []
    for first_e, last_e, run in segs:
        p0, p1 = run[0], run[-1]
        dpos = np.minimum(np.linalg.norm(run - p0, axis=1), np.linalg.norm(run - p1, axis=1))
        core = run[dpos >= trim]
        if len(core) < 2:
            core = run
        vx, vy, x0, y0 = cv2.fitLine(core.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        direction = np.array([vx, vy], np.float64)
        if np.dot(direction, p1 - p0) < 0:
            direction = -direction
        ang = np.degrees(np.arctan2(direction[1], direction[0])) % 180
        for axis in (0.0, 90.0, 180.0):
            if abs(ang - axis) <= SNAP_DEGREES:
                unit = np.array([np.cos(np.radians(axis)), np.sin(np.radians(axis))])
                direction = unit if np.dot(unit, p1 - p0) >= 0 else -unit
                x0, y0 = float(core[:, 0].mean()), float(core[:, 1].mean())
        normal = np.array([-direction[1], direction[0]])
        if np.abs((core - [x0, y0]) @ normal).max() > LINE_TOLERANCE:
            return None
        lines.append(((first_e, last_e), np.array([x0, y0], np.float64), direction, run))

    L = len(lines)
    verts = []
    for j in range(L):
        e1, p1, d1, run1 = lines[j]
        e2, p2, d2, run2 = lines[(j + 1) % L]
        turn = np.degrees(np.arccos(np.clip(np.dot(d1, d2), -1.0, 1.0)))
        if turn < MIN_CORNER_TURN:
            return None   # nearly collinear neighbours: not a real corner
        v = _line_intersection(p1, d1, p2, d2)
        if v is None:
            return None
        # Corner zone: the end of side 1, any dropped short sides, the start of side 2.
        between = _gather(pts, idx[(e1[1] + 1) % m], idx[e2[0]])
        tail = run1[np.linalg.norm(run1 - run1[-1], axis=1) < trim]
        head = run2[np.linalg.norm(run2 - run2[0], axis=1) < trim]
        zone = np.vstack([tail, between, head])
        n1, n2 = np.array([-d1[1], d1[0]]), np.array([-d2[1], d2[0]])
        dist = np.minimum(np.abs((zone - p1) @ n1), np.abs((zone - p2) @ n2))
        half_interior = np.radians(180.0 - turn) / 2.0
        allowed = min(3.0 * corner_tol, corner_tol / max(np.sin(half_interior), 0.2))
        if dist.max() > allowed:
            return None   # rounded corner: keep it a curve
        reach = 2.0 + 1.0 / max(np.sin(half_interior), 0.15)   # sharp tips are blunted by rasterization
        if np.linalg.norm(zone - v, axis=1).min() > reach:
            return None
        verts.append(v)
    verts = np.array(verts)

    # Offset every side 0.5 px from the pixel centres onto the true boundary.
    # In y-down image coordinates a positive shoelace area means the left
    # normal (-dy, dx) points INTO the polygon. The outer boundary moves
    # outwards; a hole boundary moves into the hole (the shape lies outside it).
    inward_sign = 1.0 if _signed_area(verts) > 0 else -1.0
    push = 0.5 * inward_sign * (1.0 if is_hole else -1.0)
    shifted = [(p + push * np.array([-d[1], d[0]]), d) for _, p, d, _ in lines]
    final = []
    for j in range(L):
        v = _line_intersection(shifted[j][0], shifted[j][1], shifted[(j + 1) % L][0], shifted[(j + 1) % L][1])
        if v is None:
            return None
        final.append(v)
    return np.array(final) + 0.5   # pixel-centre coords -> SVG user units


def _fit_ellipse(pts: np.ndarray, is_hole: bool) -> tuple | None:
    """Return (cx, cy, rx, ry, angle_deg) on the TRUE boundary, in SVG user units."""
    if len(pts) < 12:
        return None
    (cx, cy), (w, h), ang = cv2.fitEllipse(pts.astype(np.float32))
    if not (np.isfinite(w) and np.isfinite(h)) or min(w, h) < 4:
        return None
    rx, ry = w / 2.0, h / 2.0
    phi = np.radians(ang)
    rot = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
    u = (pts - [cx, cy]) @ rot.T
    rho = np.sqrt((u[:, 0] / rx) ** 2 + (u[:, 1] / ry) ** 2)
    radial = np.linalg.norm(u, axis=1)
    dev = np.abs(radial - radial / np.maximum(rho, 1e-9))
    if dev.max() > LINE_TOLERANCE + 0.004 * max(rx, ry):
        return None
    adj = -0.5 if is_hole else 0.5
    rx, ry = rx + adj, ry + adj
    if abs(rx - ry) <= max(0.35, 0.012 * max(rx, ry)):
        rx = ry = (rx + ry) / 2.0
    return cx + 0.5, cy + 0.5, rx, ry, float(ang)


# ── path data and rasterization ───────────────────────────────────────────────

def _poly_d(verts: np.ndarray, ox: float, oy: float) -> str:
    pts = [f"{_fmt(x + ox)},{_fmt(y + oy)}" for x, y in verts]
    return "M" + " L".join(pts) + " Z"


def _ellipse_d(e: tuple, ox: float, oy: float) -> str:
    cx, cy, rx, ry, ang = e
    phi = np.radians(ang)
    dx, dy = rx * np.cos(phi), rx * np.sin(phi)
    x0, y0 = cx + dx + ox, cy + dy + oy
    x1, y1 = cx - dx + ox, cy - dy + oy
    a = f"A{_fmt(rx)},{_fmt(ry)} {_fmt(ang)} 1 0 "
    return f"M{_fmt(x0)},{_fmt(y0)} {a}{_fmt(x1)},{_fmt(y1)} {a}{_fmt(x0)},{_fmt(y0)} Z"


_RASTER_SS = 4   # supersampling for the acceptance raster


def _raster(shape: tuple, fits: list[tuple[str, object, bool]]) -> np.ndarray:
    """
    Rasterize outer shapes (fill) and holes (clear) by area coverage: draw at
    _RASTER_SS x resolution and keep pixels that are at least half covered.
    (cv2's fill includes every pixel the outline touches, which would make each
    shape one pixel too large.)
    """
    ss = _RASTER_SS
    img = np.zeros((shape[0] * ss, shape[1] * ss), np.uint8)
    scale = 1 << _SHIFT
    for kind, geo, is_hole in sorted(fits, key=lambda f: f[2]):   # outers first
        colour = 0 if is_hole else 255
        if kind in ("polygon", "outline"):
            poly = outline.pieces_to_poly(geo) if kind == "outline" else np.asarray(geo)
            p = np.round((poly * ss - 0.5) * scale).astype(np.int32)
            cv2.fillPoly(img, [p], colour, lineType=cv2.LINE_8, shift=_SHIFT)
        else:
            cx, cy, rx, ry, ang = geo
            cv2.ellipse(img, (int(round((cx * ss - 0.5) * scale)), int(round((cy * ss - 0.5) * scale))),
                        (int(round(rx * ss * scale)), int(round(ry * ss * scale))), ang, 0, 360, colour, -1,
                        lineType=cv2.LINE_8, shift=_SHIFT)
    cover = img.reshape(shape[0], ss, shape[1], ss).mean(axis=(1, 3))
    return cover >= 127.5


# ── public API ────────────────────────────────────────────────────────────────

def fit_component(comp_mask: np.ndarray, corner_tol: float,
                  px_scale: float = 1.0) -> tuple[str, list[tuple[str, object, bool]]] | None:
    """
    Fit ONE connected shape (bool array, tight crop with a 1 px margin):
    exact primitives if it is geometric, otherwise an outline of lines,
    corners and curves if it is large and mostly straight. px_scale: mask
    pixels per source pixel. Returns (kind, fits) or None (left for Potrace).
    """
    return _fit_primitives(comp_mask, corner_tol) or _fit_outline(comp_mask, px_scale)


def _fit_outline(comp_mask: np.ndarray, px_scale: float) -> tuple[str, list] | None:
    """Lines + corners + curves (pipeline.outline), accepted only if nothing is lost."""
    mask = comp_mask > 0
    h, w = mask.shape
    if min(h, w) - 4 < OUTLINE_MIN_SIDE_SOURCE_PX * px_scale:
        return None                               # small text: noise and shape are inseparable
    tol = max(1.0, OUTLINE_TOL_SOURCE_PX * px_scale)
    # ...but never more than a quarter of the stroke width: a thin outline
    # stroke would otherwise drift by half its width.
    stroke = 2.0 * float(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3).max())
    tol = min(tol, max(0.75, 0.25 * stroke))
    min_line = max(6.0, 5.0 * px_scale)
    fits, line_len, total_len = [], 0.0, 0.0
    try:
        for pts, is_hole in outline.boundary_contours(mask):
            # A small contour (a letter counter, a dot) must not be fitted with a
            # tolerance comparable to its own size: it would collapse.
            side = float(min(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
            pieces, st = outline.fit_contour(pts, min(tol, max(0.5, side / 6.0)), min_line, px_scale)
            if not pieces:
                return None
            fits.append(("outline", pieces, is_hole))
            line_len += st["line_len"]
            total_len += st["total_len"]
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return None                               # degenerate contour: Potrace handles it
    if not fits or line_len < OUTLINE_MIN_LINE_SHARE * total_len:
        return None                               # curve-dominated: Potrace's curves are fine
    raster = _raster(mask.shape, fits)
    xor = raster ^ mask
    if xor.sum() > OUTLINE_MAX_MEAN_DEV * total_len:
        return None
    # Every hole must stay open (at least half of it) — a thin counter is not
    # caught by the thickness test below.
    nh, holes = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    for hid in range(1, nh):
        hole = holes == hid
        if hole[0].any() or hole[-1].any() or hole[:, 0].any() or hole[:, -1].any():
            continue                              # the outside, not a hole
        if np.count_nonzero(hole & ~raster) < 0.5 * np.count_nonzero(hole):
            return None
    if xor.any():
        thickness = cv2.distanceTransform(xor.astype(np.uint8), cv2.DIST_L2, 3).max()
        if thickness > OUTLINE_MAX_THICKNESS * px_scale + 0.5:
            return None                           # a dot, notch or spur would be lost
    return "outline", fits


def _fit_primitives(comp_mask: np.ndarray, corner_tol: float) -> tuple[str, list[tuple[str, object, bool]]] | None:
    """Exact polygons / circles / ellipses for a geometric shape, or None."""
    m = comp_mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None
    fits = []
    kinds = set()
    perimeter = 0.0
    for c, h in zip(contours, hierarchy[0]):
        pts = c.reshape(-1, 2).astype(np.float64)
        is_hole = h[3] >= 0
        if is_hole and len(pts) < 4:
            return None     # tiny hole: leave the shape to Potrace
        perimeter += cv2.arcLength(c, True)
        # An ellipse is the more specific model: try it first (a polygon could
        # otherwise approximate a circle with many short facets).
        ell = _fit_ellipse(pts, is_hole)
        poly = None if ell is not None else _fit_polygon(pts, is_hole, corner_tol)
        if ell is not None:
            fits.append(("ellipse", ell, is_hole))
            kinds.add("circle" if ell[2] == ell[3] else "ellipse")
        elif poly is not None:
            fits.append(("polygon", poly, is_hole))
            kinds.add("polygon")
        else:
            return None
    if not fits:
        return None
    # Accept only if the primitives reproduce the shape: mean boundary error
    # well under a pixel (XOR area per unit of outline length).
    mask = m > 0
    raster = _raster(m.shape, fits)
    xor = int(np.count_nonzero(raster ^ mask))
    union = int(np.count_nonzero(raster | mask))
    if xor > 0.45 * perimeter or (union and 1 - xor / union < 0.9):
        return None
    kind = kinds.pop() if len(kinds) == 1 else "mixed"
    return kind, fits


def extract_primitives(mask: np.ndarray, corner_tol: float = 1.25,
                       min_area: int = MIN_PRIMITIVE_AREA,
                       px_scale: float = 1.0) -> tuple[list[Primitive], np.ndarray]:
    """
    Replace geometric shapes of a boolean mask by exact primitives, and large
    mostly-straight shapes by fitted outlines. px_scale: mask pixels per
    source pixel. Returns (primitives, remaining_mask) — the remaining mask is
    traced with Potrace as usual.
    """
    mask = np.asarray(mask, bool)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return [], mask
    remaining = mask.copy()
    prims: list[Primitive] = []
    h_img, w_img = mask.shape
    candidates = [c for c in range(1, n) if stats[c, cv2.CC_STAT_AREA] >= min_area]
    candidates.sort(key=lambda c: -stats[c, cv2.CC_STAT_AREA])
    for c in candidates[:MAX_ATTEMPTS]:
        x, y, w, h = (int(stats[c, cv2.CC_STAT_LEFT]), int(stats[c, cv2.CC_STAT_TOP]),
                      int(stats[c, cv2.CC_STAT_WIDTH]), int(stats[c, cv2.CC_STAT_HEIGHT]))
        if w >= w_img - 1 and h >= h_img - 1:
            continue   # canvas-sized shape (background union): not worth fitting
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(w_img, x + w + 1), min(h_img, y + h + 1)
        sub = comp[y0:y1, x0:x1] == c
        sub = np.pad(sub, 1)
        fit = fit_component(sub, corner_tol, px_scale)
        if fit is None:
            continue
        kind, fits = fit
        ox, oy = x0 - 1, y0 - 1
        d = " ".join(_poly_d(g, ox, oy) if k == "polygon"
                     else outline.pieces_to_d(g, ox, oy) if k == "outline"
                     else _ellipse_d(g, ox, oy) for k, g, _ in fits)
        prims.append(Primitive(kind, d, (x, y, w, h)))
        remaining[y0:y1, x0:x1] &= ~(comp[y0:y1, x0:x1] == c)
    return prims, remaining
