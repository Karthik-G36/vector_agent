"""
Metrics on the vector geometry itself (no rendering).

WOBBLE — how much an outline bends back and forth at the scale of a source
pixel. Every outline is flattened, resampled every 0.25 source px and smoothed
along its length (Gaussian, sigma 1.5 source px). Its deviation from the
smoothed copy is ~0 for a straight line or a gentle curve and about the
serration amplitude for a wiggly trace of a noisy edge. Points within 3
source px of a real corner are left out (smoothing a sharp corner is not
wobble). Exact arcs (circle / ellipse primitives) are skipped.

The quality critic compares the render with the label map, so it rewards a
trace that copies serration faithfully; wobble is the measure that does not.
"""
from __future__ import annotations

import re

import numpy as np

_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_FUNC = re.compile(r"(translate|scale|matrix)\s*\(([^)]*)\)")

SAMPLE_SOURCE_PX = 0.25
SMOOTH_SOURCE_PX = 1.5
CORNER_DEGREES = 45.0
CORNER_SUPPORT_SOURCE_PX = 4.0   # a real corner still turns sharply at this scale; serration teeth do not
CORNER_EXCLUDE_SOURCE_PX = 3.0


def _affine(chain: str | None) -> np.ndarray:
    """3x3 matrix of an SVG transform chain (translate / scale / matrix)."""
    m = np.eye(3)
    for name, args in _FUNC.findall(chain or ""):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        t = np.eye(3)
        if name == "translate":
            t[0, 2], t[1, 2] = v[0], (v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            t[0, 0], t[1, 1] = v[0], (v[1] if len(v) > 1 else v[0])
        else:
            t[:2, :] = np.array(v[:6]).reshape(3, 2).T
        m = m @ t
    return m


def _cubic(p0, p1, p2, p3):
    n = int(np.clip(np.linalg.norm(p3 - p0) / 0.5, 4, 64))
    t = np.linspace(0, 1, n + 1)[1:, None]
    mt = 1 - t
    return mt ** 3 * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t ** 3 * p3


def flatten_path(d: str) -> list[np.ndarray]:
    """Closed / open subpaths of SVG path data as polylines. Subpaths with arcs are dropped (exact)."""
    toks = _TOKEN.findall(d)
    out: list[np.ndarray] = []
    pts: list[np.ndarray] = []
    has_arc = False
    cur = np.zeros(2)
    start = np.zeros(2)
    cmd = None
    i = 0

    def num(k):
        return np.array([float(toks[i + k]), float(toks[i + k + 1])])

    def flush():
        nonlocal pts, has_arc
        if len(pts) >= 3 and not has_arc:
            out.append(np.array(pts))
        pts, has_arc = [], False

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                cur = start.copy()
                flush()
                continue
        if cmd is None:
            i += 1
            continue
        rel = cmd.islower()
        c = cmd.upper()
        base = cur if rel else np.zeros(2)
        if c == "M":
            flush()
            cur = base + num(0)
            start = cur.copy()
            pts = [cur.copy()]
            i += 2
            cmd = "l" if rel else "L"
        elif c == "L":
            cur = base + num(0)
            pts.append(cur.copy())
            i += 2
        elif c in "HV":
            v = float(toks[i])
            cur = cur.copy()
            k = 0 if c == "H" else 1
            cur[k] = (cur[k] if rel else 0.0) + v
            pts.append(cur.copy())
            i += 1
        elif c == "C":
            p1, p2, p3 = base + num(0), base + num(2), base + num(4)
            pts += list(_cubic(cur, p1, p2, p3))
            cur = p3
            i += 6
        elif c in "SQ":
            k = 4
            p3 = base + num(k - 2)
            pts.append(p3)
            cur = p3
            i += k
        elif c == "T":
            cur = base + num(0)
            pts.append(cur.copy())
            i += 2
        elif c == "A":
            has_arc = True
            cur = base + num(5)
            pts.append(cur.copy())
            i += 7
        else:
            i += 1
    flush()
    return out


def _resample(poly: np.ndarray, step: float) -> np.ndarray:
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-9:
        return poly[:1]
    t = np.arange(0.0, s[-1], step)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def _wobble_samples(poly: np.ndarray) -> np.ndarray:
    """Per-sample deviation from the smoothed outline (source px), corners excluded."""
    p = _resample(poly, SAMPLE_SOURCE_PX)
    n = len(p)
    sig = SMOOTH_SOURCE_PX / SAMPLE_SOURCE_PX
    r = int(np.ceil(3 * sig))
    if n < 2 * r + 4:
        return np.empty(0)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    k /= k.sum()
    ext = np.vstack([p[-r:], p, p[:r]])
    sm = np.stack([np.convolve(ext[:, j], k, mode="valid") for j in range(2)], 1)
    dev = np.linalg.norm(p - sm, axis=1)
    s = int(round(CORNER_SUPPORT_SOURCE_PX / SAMPLE_SOURCE_PX))
    v1 = p - np.roll(p, s, axis=0)
    v2 = np.roll(p, -s, axis=0) - p
    cos = np.sum(v1 * v2, 1) / np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9)
    corner = np.degrees(np.arccos(np.clip(cos, -1, 1))) >= CORNER_DEGREES
    if corner.any():
        reach = int(round(CORNER_EXCLUDE_SOURCE_PX / SAMPLE_SOURCE_PX))
        near = np.convolve(np.r_[corner[-reach:], corner, corner[:reach]].astype(float),
                           np.ones(2 * reach + 1), mode="valid") > 0
        dev = dev[~near]
    return dev


def outline_wobble(svg_text: str, source_px: float = 1.0) -> dict:
    """
    Wobble of every outline in an SVG, in SOURCE pixels. source_px: SVG user
    units per source pixel. Returns {"wobble_px": mean, "wobble_p95": 95th pct}.
    """
    from pipeline.svg_utils import read_path_groups

    devs = []
    for chain, ds in read_path_groups(svg_text):
        m = _affine(chain)
        for d in ds:
            for poly in flatten_path(d):
                q = (poly @ m[:2, :2].T + m[:2, 2]) / max(source_px, 1e-9)
                devs.append(_wobble_samples(q))
    devs = [x for x in devs if len(x)]
    if not devs:
        return {"wobble_px": 0.0, "wobble_p95": 0.0}
    allv = np.concatenate(devs)
    return {"wobble_px": round(float(allv.mean()), 4), "wobble_p95": round(float(np.percentile(allv, 95)), 4)}
