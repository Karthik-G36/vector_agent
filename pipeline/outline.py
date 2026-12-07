"""
Outline fitting: straight lines, sharp corners and smooth curves.

Potrace follows the pixels: when the source edge is serrated (poor
anti-aliasing, JPEG noise) every serration becomes a wiggle in the vector,
because Potrace's tolerance is about half a pixel. A designer would draw the
same outline as a few straight lines meeting at sharp corners, with smooth
curves in between. This module fits that model:

  1. LINES    Douglas-Peucker segments are grown into maximal straight runs
              while one least-squares line explains every boundary point within
              `tol` (about one source pixel: noise smaller than that is ignored).
              A run that bends systematically (a chord of a curve) is not a line.
  2. CORNERS  Two lines that meet at a short junction are joined at their
              intersection: a sharp corner, also where blur rounded it off.
  3. CURVES   Everything else is smoothed along the outline and fitted with
              cubic Béziers (Schneider's algorithm). A curve that leaves a line
              along its direction joins it tangentially (no kink).
  4. FACETS   A short line that joins curves smoothly at both ends is a facet of
              a curve, not a straight edge, and is fitted as part of the curve:
              real straight edges are long or end at a hard corner.

Coordinates: mask pixel (x, y) covers [x, x+1] x [y, y+1] (SVG user units).
Callers verify the result against the mask (pipeline.shapes) and fall back to
Potrace when it does not reproduce the shape.
"""
from __future__ import annotations

import cv2
import numpy as np

SS = 4                    # supersampling for boundary extraction (0.5 iso-line)
MIN_CORNER_TURN = 12.0    # degrees: flatter junctions between two lines are not corners
JOIN_TURN = 45.0          # degrees: a curve leaving a line within this angle joins it smoothly;
                          # a short line needs a turn of at least this at one end to stay a line
CURVE_CORNER = 60.0       # degrees: a turn inside a curve zone that makes a corner
SNAP_DEGREES = 3.0        # lines this close to horizontal / vertical are snapped exactly
                          # (in lettering a 1-3 degree tilt is noise; the caller's raster
                          # check rejects a snap that moves an edge too far)
MERGE_TOL = 1.5           # nearly collinear neighbouring lines merge within this x tol
CURVE_TOL = 0.5           # x tol for Bézier fitting: curves are fitted to the SMOOTHED outline
                          # (noise already removed), so they can follow it closely; only line
                          # detection needs the full noise tolerance
BOW_SOURCE_PX = 0.25      # source px: a bend this visible makes a run a curve, however long
BOW_NOISE = 1.0           # ...unless the measurement noise is larger: on a straight but pixel-
                          # stepped edge the fitted bow scatters by ~BOW_NOISE / sqrt(L) source px
                          # (L in source px), so short runs need a bigger bend to count


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def boundary_contours(mask: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """
    Closed contours of a boolean mask on its TRUE boundary — the 0.5 iso-line
    of the bilinear interpolant, so an axis-aligned edge lies exactly on the
    pixel edge and a staircase is cut through its middle. Returns
    [(points (N, 2), is_hole)].
    """
    m = np.pad(mask.astype(np.float32), 1)
    up = cv2.resize(m, (m.shape[1] * SS, m.shape[0] * SS), interpolation=cv2.INTER_LINEAR) >= 0.5
    cs, hier = cv2.findContours(up.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    out = []
    for c, h in zip(cs, hier[0]):
        p = (c.reshape(-1, 2).astype(np.float64) + 0.5) / SS - 1.0
        is_hole = bool(h[3] >= 0)
        if len(p) >= 3:
            # The contour runs through boundary up-pixel centres, half an
            # up-pixel inside the iso-line: push it out of the region.
            t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            left = np.stack([-t[:, 1], t[:, 0]], 1)            # into the polygon when area > 0
            inside = 1.0 if _signed_area(p) > 0 else -1.0
            p = p + (0.5 / SS) * inside * (1.0 if is_hole else -1.0) * left
        if len(p) > 24:
            p = p[::2]
        out.append((p, is_hole))
    return out


# ── geometry helpers ──────────────────────────────────────────────────────────

def _ring(p: np.ndarray, start: int, length: int) -> np.ndarray:
    return p[(start + np.arange(length)) % len(p)]


def _fit_line(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares line (centre, unit direction along q) and the max deviation."""
    c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    d = vt[0]
    if np.dot(d, q[-1] - q[0]) < 0:
        d = -d
    ang = np.degrees(np.arctan2(d[1], d[0])) % 180
    for axis in (0.0, 90.0, 180.0):
        if abs(ang - axis) <= SNAP_DEGREES:
            u = np.array([np.cos(np.radians(axis)), np.sin(np.radians(axis))])
            d = u if np.dot(u, d) >= 0 else -u
    nrm = np.array([-d[1], d[0]])
    return c, d, float(np.abs((q - c) @ nrm).max())


def _bow(q: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """
    Systematic bend of a run: the sagitta of a parabola fitted to the
    residuals along the line. A straight edge has random residuals (bow ~ 0);
    a chord of a curve bends. The ends (where blur rounds the adjacent
    corners) are left out.
    """
    trim = len(q) // 8
    if trim and len(q) - 2 * trim >= 6:
        q = q[trim:len(q) - trim]
    if len(q) < 6:
        return 0.0
    s = (q - c) @ d
    r = (q - c) @ np.array([-d[1], d[0]])
    k = np.polyfit(s, r, 2)[0]
    half = 0.5 * float(s.max() - s.min())
    return abs(float(k)) * half * half


def _project(pt: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    return c + d * float(np.dot(pt - c, d))


def _intersect(c1, d1, c2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-9:
        return None
    t = ((c2[0] - c1[0]) * d2[1] - (c2[1] - c1[1]) * d2[0]) / cross
    return c1 + t * d1


def _dp_indices(p: np.ndarray, eps: float) -> list[int]:
    """Douglas-Peucker on a closed contour; sorted vertex indices."""
    n = len(p)
    far = int(np.argmax(np.linalg.norm(p - p[0], axis=1)))
    ext = np.vstack([p, p[:1]])
    keep = {0, far}
    stack = [(0, far), (far, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = ext[a:b + 1]
        chord = ext[b] - ext[a]
        if np.linalg.norm(chord) < 1e-9:
            dist = np.linalg.norm(seg - ext[a], axis=1)
        else:
            d = _unit(chord)
            dist = np.abs((seg - ext[a]) @ np.array([-d[1], d[0]]))
        k = int(np.argmax(dist))
        if dist[k] > eps:
            keep.add((a + k) % n)
            stack += [(a, a + k), (a + k, b)]
    return sorted(keep)


def _smooth_open(q: np.ndarray, sigma_pts: float) -> np.ndarray:
    """Gaussian smoothing along an open polyline; the end points stay fixed."""
    if sigma_pts < 0.5 or len(q) < 5:
        return q
    r = min(int(np.ceil(2.5 * sigma_pts)), len(q) - 2)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    pad = np.vstack([2 * q[0] - q[r:0:-1], q, 2 * q[-1] - q[-2:-r - 2:-1]])   # odd reflection
    sm = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(2)], 1)
    sm[0], sm[-1] = q[0], q[-1]
    return sm


def _smooth_closed(p: np.ndarray, sigma_pts: float) -> np.ndarray:
    n = len(p)
    r = int(np.ceil(2.5 * sigma_pts))
    if sigma_pts < 0.5 or n <= 2 * r + 1:
        return p
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    ext = np.vstack([p[-r:], p, p[:r]])
    return np.stack([np.convolve(ext[:, i], k, mode="valid") for i in range(2)], 1)


# ── cubic Bézier fitting (Schneider, "An Algorithm for Automatically Fitting
#    Digitized Curves", Graphics Gems 1990) ────────────────────────────────────

def _bez(b: np.ndarray, t: np.ndarray) -> np.ndarray:
    mt = 1 - t
    return ((mt ** 3)[:, None] * b[0] + (3 * mt * mt * t)[:, None] * b[1]
            + (3 * mt * t * t)[:, None] * b[2] + (t ** 3)[:, None] * b[3])


def _bez1(b, t):
    mt = 1 - t
    return ((3 * mt * mt)[:, None] * (b[1] - b[0]) + (6 * mt * t)[:, None] * (b[2] - b[1])
            + (3 * t * t)[:, None] * (b[3] - b[2]))


def _bez2(b, t):
    return (6 * (1 - t))[:, None] * (b[2] - 2 * b[1] + b[0]) + (6 * t)[:, None] * (b[3] - 2 * b[2] + b[1])


def _chord_param(q: np.ndarray) -> np.ndarray:
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(q))


def _generate(q, u, t1, t2) -> np.ndarray:
    """Least-squares control points for fixed end points and end tangents."""
    p0, p3 = q[0], q[-1]
    a1v = (3 * (1 - u) ** 2 * u)[:, None] * t1
    a2v = (3 * (1 - u) * u ** 2)[:, None] * t2
    c00, c01, c11 = np.sum(a1v * a1v), np.sum(a1v * a2v), np.sum(a2v * a2v)
    tmp = q - _bez(np.array([p0, p0, p3, p3]), u)
    x0, x1 = np.sum(a1v * tmp), np.sum(a2v * tmp)
    det = c00 * c11 - c01 * c01
    seg = float(np.linalg.norm(p3 - p0))
    a1 = a2 = 0.0
    if abs(det) > 1e-12:
        a1 = (x0 * c11 - c01 * x1) / det
        a2 = (c00 * x1 - c01 * x0) / det
    if a1 < 1e-6 * seg or a2 < 1e-6 * seg:
        a1 = a2 = seg / 3.0
    return np.array([p0, p0 + a1 * t1, p3 + a2 * t2, p3])


def _reparam(q, b, u):
    """One Newton-Raphson step towards the closest curve parameter of each point."""
    d = _bez(b, u) - q
    d1, d2 = _bez1(b, u), _bez2(b, u)
    num = np.sum(d * d1, axis=1)
    den = np.sum(d1 * d1, axis=1) + np.sum(d * d2, axis=1)
    ok = np.abs(den) > 1e-12
    step = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
    return np.clip(u - step, 0, 1)


def _end_tangent(q: np.ndarray, w: int) -> np.ndarray:
    """Unit tangent at q[0] pointing into the curve, from a short line fit."""
    seg = q[:int(np.clip(w, 2, len(q)))]
    if len(seg) < 2:
        return _unit(q[-1] - q[0])
    c = seg.mean(0)
    _, _, vt = np.linalg.svd(seg - c, full_matrices=False)
    d = vt[0]
    return d if np.dot(d, seg[-1] - seg[0]) >= 0 else -d


def fit_cubics(q: np.ndarray, t1, t2, tol: float, w: int, depth: int = 0) -> list[np.ndarray]:
    """Cubic Béziers through the open polyline q; t1 / t2: unit tangents into the curve, or None."""
    if t1 is None:
        t1 = _end_tangent(q, w)
    if t2 is None:
        t2 = _end_tangent(q[::-1], w)
    if len(q) <= 3 or depth > 10:
        seg = float(np.linalg.norm(q[-1] - q[0])) / 3.0
        return [np.array([q[0], q[0] + seg * t1, q[-1] + seg * t2, q[-1]])]
    u = _chord_param(q)
    b = _generate(q, u, t1, t2)
    err = np.linalg.norm(_bez(b, u) - q, axis=1)
    if err.max() <= tol:
        return [b]
    if err.max() <= 4 * tol:
        for _ in range(8):
            u = _reparam(q, b, u)
            b = _generate(q, u, t1, t2)
            err = np.linalg.norm(_bez(b, u) - q, axis=1)
            if err.max() <= tol:
                return [b]
    k = int(np.clip(np.argmax(err), 2, len(q) - 3))
    s = max(1, min(w // 2, k, len(q) - 1 - k))
    tc = _unit(q[k - s] - q[k + s])
    return (fit_cubics(q[:k + 1], t1, tc, tol, w, depth + 1)
            + fit_cubics(q[k:], -tc, t2, tol, w, depth + 1))


def _turn_corners(q: np.ndarray, s: int, min_angle: float) -> list[int]:
    """Indices where the polyline turns by at least min_angle at a support of s points."""
    n = len(q)
    if n < 2 * s + 1:
        return []
    v1 = q[s:n - s] - q[:n - 2 * s]
    v2 = q[2 * s:] - q[s:n - s]
    cos = np.sum(v1 * v2, 1) / np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out: list[int] = []
    for i in np.argsort(-ang):
        if ang[i] < min_angle:
            break
        if all(abs(i + s - j) > s for j in out):
            out.append(int(i + s))
    return sorted(out)


# ── line runs and junctions ───────────────────────────────────────────────────

def _straight_runs(p: np.ndarray, tol: float, min_line: float, px: float = 1.0) -> list[list]:
    """Maximal straight runs [start, length, centre, direction] of a closed contour."""
    n = len(p)
    idx = _dp_indices(p, tol)
    m = len(idx)
    chords = [float(np.linalg.norm(p[idx[(e + 1) % m]] - p[idx[e]])) for e in range(m)]
    claimed = np.zeros(m, bool)
    runs = []
    def bow_ok(q, c, d):
        # The bow is fitted over the whole run, so pixel noise averages out as
        # the run grows: a run is a curve when its bend is both visible and
        # above the noise for its length — in source px, so the same at any size.
        length = max(float(np.linalg.norm(q[-1] - q[0])) / px, 1.0)
        return _bow(q, c, d) <= px * max(BOW_SOURCE_PX, BOW_NOISE / np.sqrt(length))

    def span(lo, hi):
        start = idx[lo]
        return start, ((idx[(hi + 1) % m] - start) % n) + 1

    def straight(lo, hi):
        st, ln = span(lo, hi)
        return ln <= n and _fit_line(_ring(p, st, ln))[2] <= tol

    for e in np.argsort(chords)[::-1]:
        e = int(e)
        if claimed[e] or chords[e] < 0.5 * min_line or not straight(e, e):
            continue
        lo = hi = e
        while not claimed[(hi + 1) % m] and (hi + 1) % m != lo and straight(lo, (hi + 1) % m):
            hi = (hi + 1) % m
        while not claimed[(lo - 1) % m] and (lo - 1) % m != hi and straight((lo - 1) % m, hi):
            lo = (lo - 1) % m
        # A run that grew into the start of a curve bends at that end: shrink it.
        while True:
            st, ln = span(lo, hi)
            q = _ring(p, st, ln)
            c, d, _ = _fit_line(q)
            if bow_ok(q, c, d) or lo == hi:
                break
            options = []
            for side, (a, b) in (("lo", ((lo + 1) % m, hi)), ("hi", (lo, (hi - 1) % m))):
                if (side == "lo" and lo == e) or (side == "hi" and hi == e):
                    continue
                s2, l2 = span(a, b)
                q2 = _ring(p, s2, l2)
                c2, d2, _ = _fit_line(q2)
                options.append((_bow(q2, c2, d2), side))
            if not options:
                break
            if min(options)[1] == "lo":
                lo = (lo + 1) % m
            else:
                hi = (hi - 1) % m
        if np.linalg.norm(q[-1] - q[0]) < min_line or not bow_ok(q, c, d):
            continue                                   # a chord of a curve, not a line
        k = lo
        while True:
            claimed[k] = True
            if k == hi:
                break
            k = (k + 1) % m
        runs.append([st, ln, c, d])

    # One edge split into two nearly collinear runs (a one-pixel step in the
    # mask stopped the growth) would get a false corner: merge such neighbours
    # when one line explains both within MERGE_TOL * tol.
    runs.sort(key=lambda r: r[0])
    merged = True
    while merged and len(runs) > 1:
        merged = False
        for j in range(len(runs)):
            a, b = runs[j], runs[(j + 1) % len(runs)]   # includes the pair across the list start
            if not _soft_neighbours(a, b, n):
                continue
            ln = (b[0] + b[1] - a[0]) % n or n
            q = _ring(p, a[0], ln)
            c, d, dev = _fit_line(q)
            if dev <= MERGE_TOL * tol and bow_ok(q, c, d):
                runs[j] = [a[0], ln, c, d]
                runs.pop((j + 1) % len(runs))
                merged = True
                break

    # Neighbours that meet almost straight but are not one line together are
    # chords of a gentle curve (each half passed the bow test on its own): a
    # designer would draw one curve there, not two lines with a kink or jog.
    if len(runs) > 1:
        soft = set()
        for j in range(len(runs)):
            a, b = runs[j], runs[(j + 1) % len(runs)]
            if a is not b and _soft_neighbours(a, b, n):
                soft |= {j, (j + 1) % len(runs)}
        runs = [r for k, r in enumerate(runs) if k not in soft]
    return runs


def _soft_neighbours(a, b, n: int) -> bool:
    """Run b follows run a (sharing an end vertex or after a short gap) at a turn below MIN_CORNER_TURN."""
    gap = (b[0] - (a[0] + a[1])) % n
    if gap > n // 2:
        gap -= n                     # runs that share their end vertex overlap by one point: -1
    return -2 <= gap <= max(3, n // 50) and _angle(a[3], b[3]) < MIN_CORNER_TURN


def _trim_end(p, run, idx, direction, tol, w):
    """
    Move a line's end (direction +1) or start (-1) back to where the outline
    starts bending away from it — a curve that leaves a line gently stays
    within tol of it for a while, so the line has absorbed its first pixels.
    Never trims more than a third of the run.
    """
    n = len(p)
    _, ln, c, d = run
    nrm = np.array([-d[1], d[0]])
    beyond = p[(idx + direction * np.arange(1, w + 1)) % n]
    side = float(np.sign(np.mean((beyond - c) @ nrm)))
    if side == 0:
        return idx
    limit = max(0, min(ln // 3, 4 * w))
    for k in range(limit):
        j = idx - direction * k
        if side * float((p[j % n] - c) @ nrm) <= 0.25 * tol:
            return j
    return idx - direction * limit


def _junction(p, a, b, last, tol, w) -> dict:
    """
    How line run a hands over to the next run b: a sharp corner at the
    intersection of the two lines, or a curve zone between them. a_turn /
    b_turn: the angle at which the outline leaves a / enters b.
    """
    n = len(p)
    a_end = a[0] + a[1] - 1
    b_start = b[0] + (n if last else 0)
    gap = p[np.arange(a_end + 1, b_start) % n]
    glen = float(np.sum(np.linalg.norm(np.diff(np.vstack([p[a_end % n], gap, p[b_start % n]]), axis=0), axis=1)))
    turn = _angle(a[3], b[3])
    v = _intersect(a[2], a[3], b[2], b[3]) if a is not b else None
    near = np.vstack([p[(a_end - np.arange(w)) % n], gap, p[(b_start + np.arange(w)) % n]])
    half = np.radians(180.0 - turn) / 2.0
    reach = tol + 1.5 / max(np.sin(half), 0.2)          # sharp tips are blunted more
    if (turn >= MIN_CORNER_TURN and v is not None and glen <= max(4.0 * tol, 5.0)
            and np.linalg.norm(near - v, axis=1).min() <= reach):
        return {"kind": "corner", "a_point": v, "b_point": v, "a_turn": turn, "b_turn": turn}
    a_end = _trim_end(p, a, a_end, +1, tol, w)
    b_start = _trim_end(p, b, b_start, -1, tol, w)
    gap = p[np.arange(a_end + 1, b_start) % n]
    e0 = _project(p[a_end % n], a[2], a[3])
    s1 = _project(p[b_start % n], b[2], b[3])
    zone = np.vstack([e0, gap, s1]) if len(gap) else np.vstack([e0, s1])
    if len(zone) >= 4:
        t_in, t_out = _end_tangent(zone, w), _end_tangent(zone[::-1], w)
    else:
        t_in = _unit(zone[-1] - zone[0])
        t_out = -t_in
    return {"kind": "zone", "zone": zone, "a_point": e0, "b_point": s1,
            "a_turn": _angle(t_in, a[3]), "b_turn": _angle(t_out, -b[3])}


# ── the contour fitter ────────────────────────────────────────────────────────

def _fit_curve_zone(zone, t1, t2, tol, w, sup, sigma_pts) -> tuple[list, int]:
    cuts = _turn_corners(zone, sup, CURVE_CORNER)
    bounds = [0] + cuts + [len(zone) - 1]
    out = []
    for k in range(len(bounds) - 1):
        q = _smooth_open(zone[bounds[k]:bounds[k + 1] + 1], sigma_pts)
        ta = t1 if k == 0 else None
        tb = t2 if k == len(bounds) - 2 else None
        out += [("C", bz) for bz in fit_cubics(q, ta, tb, CURVE_TOL * tol, w)]
    return out, len(cuts)


def _fit_closed_curve(p, tol, w, sup, sigma_pts) -> list:
    n = len(p)
    ext = np.vstack([p[-sup:], p, p[:sup]])
    cuts = sorted({c - sup for c in _turn_corners(ext, sup, CURVE_CORNER) if sup <= c < n + sup})
    if not cuts:                                   # no corners: smooth the loop, split in two
        p = _smooth_closed(p, sigma_pts)
        pieces = []
        for a, b in ((0, n // 2), (n // 2, n)):
            q = p[np.arange(a, b + 1) % n]
            ta = _unit(p[(a + w // 2) % n] - p[(a - w // 2) % n])
            tb = -_unit(p[(b + w // 2) % n] - p[(b - w // 2) % n])
            pieces += [("C", bz) for bz in fit_cubics(q, ta, tb, CURVE_TOL * tol, w)]
        return pieces
    pieces = []
    for k in range(len(cuts)):
        a, b = cuts[k], cuts[(k + 1) % len(cuts)]
        length = ((b - a) % n) + 1 if len(cuts) > 1 else n + 1
        q = _smooth_open(_ring(p, a, length), sigma_pts)
        pieces += [("C", bz) for bz in fit_cubics(q, None, None, CURVE_TOL * tol, w)]
    return pieces


def fit_contour(p: np.ndarray, tol: float, min_line: float, px: float = 1.0) -> tuple[list, dict]:
    """
    Fit one closed contour. Returns (pieces, stats): pieces are ("L", p0, p1)
    and ("C", bezier(4, 2)) forming a closed outline; stats count lines,
    corners and curves and give the straight share of the outline length.
    tol: max deviation in px (about one source pixel); min_line: shortest
    straight run kept as a line; px: contour units per source pixel.
    """
    n = len(p)
    step = float(np.mean(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)))
    step = max(step, 1e-6)
    w = max(3, int(round(2.0 * tol / step)))                 # points over ~2*tol of arc
    sup = max(3, int(round(max(3.0, 2.5 * tol) / step)))     # corner-detection support
    sigma_pts = tol / step                                   # curve smoothing: one tolerance of arc
    stats = {"lines": 0, "corners": 0, "curves": 0, "line_len": 0.0, "total_len": step * n}

    runs = _straight_runs(p, tol, min_line, px) if n >= 8 else []
    if runs:
        runs.sort(key=lambda r: r[0])
        shift = runs[0][0]                                   # start at the first run: no run wraps
        p = np.roll(p, -shift, axis=0)
        for r in runs:
            r[0] = (r[0] - shift) % n

    # Facets: a short line joining curves smoothly at both ends belongs to the curve.
    long_line = max(3.0 * min_line, 6.0 * tol)
    junc: list[dict] = []
    while runs:
        L = len(runs)
        junc = [_junction(p, runs[j], runs[(j + 1) % L], j + 1 == L, tol, w) for j in range(L)]
        demote = None
        for j, r in enumerate(runs):
            q = _ring(p, r[0], r[1])
            if np.linalg.norm(q[-1] - q[0]) >= long_line:
                continue
            if junc[j]["a_turn"] < JOIN_TURN and junc[j - 1]["b_turn"] < JOIN_TURN:
                if demote is None or r[1] < runs[demote][1]:
                    demote = j
        if demote is None:
            break
        runs.pop(demote)

    if not runs:
        pieces = _fit_closed_curve(p, tol, w, sup, sigma_pts)
        stats["curves"] = len(pieces)
        return pieces, stats

    L = len(runs)
    starts, ends = [None] * L, [None] * L
    for j in range(L):
        ends[j] = junc[j]["a_point"]
        starts[(j + 1) % L] = junc[j]["b_point"]
    pieces: list = []
    for j in range(L):
        a, b, jn = runs[j], runs[(j + 1) % L], junc[j]
        pieces.append(("L", starts[j], ends[j]))
        stats["lines"] += 1
        stats["line_len"] += float(np.linalg.norm(ends[j] - starts[j]))
        if jn["kind"] == "corner":
            stats["corners"] += 1
            continue
        zone = jn["zone"]
        if len(zone) < 4:
            pieces.append(("L", zone[0], zone[-1]))
            continue
        t1 = a[3] if jn["a_turn"] < JOIN_TURN else None
        t2 = -b[3] if jn["b_turn"] < JOIN_TURN else None
        curve, cuts = _fit_curve_zone(zone, t1, t2, tol, w, sup, sigma_pts)
        pieces += curve
        stats["curves"] += len(curve)
        stats["corners"] += cuts + (t1 is None) + (t2 is None)
    return pieces, stats


# ── output ────────────────────────────────────────────────────────────────────

def _f(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def pieces_to_d(pieces: list, ox: float = 0.0, oy: float = 0.0) -> str:
    """SVG path data (absolute) for one closed outline, offset by (ox, oy)."""
    first = pieces[0][1] if pieces[0][0] == "L" else pieces[0][1][0]
    out = [f"M{_f(first[0] + ox)},{_f(first[1] + oy)}"]
    for pc in pieces:
        if pc[0] == "L":
            out.append(f"L{_f(pc[2][0] + ox)},{_f(pc[2][1] + oy)}")
        else:
            out.append("C" + " ".join(f"{_f(x + ox)},{_f(y + oy)}" for x, y in pc[1][1:]))
    out.append("Z")
    return "".join(out)


def pieces_to_poly(pieces: list, k: int = 12) -> np.ndarray:
    """Dense polygon of an outline (curves sampled at k points) for rasterization."""
    pts = []
    for pc in pieces:
        if pc[0] == "L":
            pts += [pc[1], pc[2]]
        else:
            pts += list(_bez(pc[1], np.linspace(0, 1, k)))
    return np.array(pts)
