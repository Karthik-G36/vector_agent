"""
Gradient regions: merge the colour bands of a smooth shading back into one
shape with one gradient fill.

The palette clusters colours, so a smooth shading (the Instagram glow, the
teal background of the UEFA logo, a figure shaded from orange to red) is cut
into bands, one palette colour each. Traced as is, that is a posterized,
banded vector. Following Chakraborty et al. ("Image Vectorization via
Gradient Reconstruction", Eurographics 2025) the image is instead split along
real colour DISCONTINUITIES only, and each smooth region is filled with a
solid colour, a linear or a radial gradient:

  1. connected components of the palette label map are the building blocks
     (flat features — letters, a TM mark, thin outlines — keep their own
     colour exactly as before);
  2. two neighbouring components are one region when the border between them
     is SOFT: the source colour changes slowly across it (a band border inside
     a ramp), not with the jump of a real edge. Measured as the CIELAB
     gradient magnitude per SOURCE pixel along the shared border;
  3. each merged region of 2+ bands gets a linear or radial gradient
     (pipeline.gradients) if one explains it; otherwise its bands stay.
"""
from __future__ import annotations

import cv2
import numpy as np

SOFT_EDGE = 4.0          # mean dE per source px along a border below this: soft (inside a ramp)
MIN_BORDER_PX = 6        # shorter shared borders do not merge
REGION_FIT_DE = 8.0      # merged region: core pixels within this of the gradient "fit"
REGION_MIN_FIT = 0.85    # ...this share of them (bands it replaces are off by up to half a band)
MAX_REGION_COLOURS = 64  # palette entries after merging (each gradient region is one)
BAND_SLACK_DE = 1.0      # a gradient may be this much worse (mean dE) than its bands: it has no steps
REGION_MAX_TRAVEL = 4.0  # back-and-forth allowed in a merged region (metal: dark-light-dark)
MIN_SHADED_PX = 2000     # a single-colour region this big may be a shading inside one colour class
SHADED_DE = 4.0          # ...when its flat colour is off by more than this on average
MAX_HARD_INSIDE = 0.03   # share of a region's interior allowed above SOFT_EDGE


def edge_magnitude(lab: np.ndarray, upscale: float) -> np.ndarray:
    """CIELAB gradient magnitude in dE per SOURCE pixel (lightly smoothed against noise)."""
    sigma = max(0.7, 0.5 * upscale)
    sm = cv2.GaussianBlur(np.ascontiguousarray(lab, np.float32), (0, 0), sigma)
    mag = np.zeros(lab.shape[:2], np.float32)
    for c in range(3):
        ch = np.ascontiguousarray(sm[:, :, c])
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        mag = np.maximum(mag, np.hypot(gx, gy))
    return mag * float(upscale)


def _components(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Component id per pixel (-1 transparent) and the palette label of each component."""
    comp = np.full(labels.shape, -1, np.int32)
    comp_label = []
    nxt = 0
    for k in np.unique(labels):
        if k < 0:
            continue
        n, c = cv2.connectedComponents((labels == k).astype(np.uint8), connectivity=8)
        sel = c > 0
        comp[sel] = c[sel] - 1 + nxt
        comp_label += [int(k)] * (n - 1)
        nxt += n - 1
    return comp, np.array(comp_label, np.int64)


def _soft_pairs(comp: np.ndarray, mag: np.ndarray) -> list[tuple[int, int]]:
    """Neighbouring components whose shared border is soft."""
    keys, vals = [], []
    for a, b, ma, mb in ((comp[:, :-1], comp[:, 1:], mag[:, :-1], mag[:, 1:]),
                         (comp[:-1, :], comp[1:, :], mag[:-1, :], mag[1:, :])):
        m = (a != b) & (a >= 0) & (b >= 0)
        lo, hi = np.minimum(a[m], b[m]).astype(np.int64), np.maximum(a[m], b[m]).astype(np.int64)
        keys.append(lo * (int(comp.max()) + 1) + hi)
        vals.append(np.maximum(ma[m], mb[m]))
    if not keys:
        return []
    key, val = np.concatenate(keys), np.concatenate(vals)
    if not len(key):
        return []
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    mean = np.bincount(inv, weights=val) / cnt
    n = int(comp.max()) + 1
    ok = (cnt >= MIN_BORDER_PX) & (mean < SOFT_EDGE)
    return [(int(u // n), int(u % n)) for u in uniq[ok]]


def _beats_bands(g, region, flat, lab, labels, centers) -> bool:
    """The gradient is about as close to the source as the bands it replaces (and smooth)."""
    from pipeline.palette import _rgb_f_to_lab
    ys, xs = np.nonzero(region & flat)
    if len(ys) > 40_000:
        sel = np.random.default_rng(0).choice(len(ys), 40_000, replace=False)
        ys, xs = ys[sel], xs[sel]
    src = lab[ys, xs].astype(np.float64)
    bands = np.linalg.norm(src - np.asarray(centers, np.float64)[labels[ys, xs]], axis=1).mean()
    grad = np.linalg.norm(src - _rgb_f_to_lab(g.evaluate(xs, ys)), axis=1).mean()
    return grad <= bands + BAND_SLACK_DE


def _soft_inside(region: np.ndarray, mag: np.ndarray, upscale: float) -> bool:
    """No real edge inside the region (2 source px away from its border): one smooth shape."""
    r = max(3, int(round(2 * upscale)))
    inner = cv2.erode(region.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    if inner.sum() < 50:
        return False
    return float(np.mean(mag[inner] >= SOFT_EDGE)) <= MAX_HARD_INSIDE


def merge_gradient_regions(rgb: np.ndarray, lab: np.ndarray, flat: np.ndarray, labels: np.ndarray,
                           centers: np.ndarray, upscale: float):
    """
    Returns (labels, centers, gradients, stats) with each accepted gradient
    region as its own label (appended after the palette colours), or None if
    no region was merged. Colours that no longer own any pixel are dropped by
    the caller's re-sort.
    """
    from pipeline.gradients import fit_gradient

    comp, comp_label = _components(labels)
    if len(comp_label) < 2:
        return None
    mag = edge_magnitude(lab, upscale)
    parent = list(range(len(comp_label)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in _soft_pairs(comp, mag):
        if comp_label[a] != comp_label[b]:
            parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(len(comp_label)):
        groups.setdefault(find(i), []).append(i)

    out = labels.copy()
    new_centers = [c for c in np.asarray(centers, np.float32)]
    gradients = {}
    merged = tried = 0
    sizes = np.bincount(comp[comp >= 0], minlength=len(comp_label))
    cand = []
    for members in groups.values():
        if len({int(comp_label[m]) for m in members}) >= 2:
            cand.append(members)                       # bands of one ramp
        elif sizes[members].sum() >= MIN_SHADED_PX:
            cand.append(members)                       # maybe a shading inside one colour class
    cand.sort(key=lambda m: -int(sizes[m].sum()))
    for members in cand:
        if len(new_centers) >= MAX_REGION_COLOURS:
            break
        region = np.isin(comp, members)
        if len({int(comp_label[m]) for m in members}) < 2:
            # one colour class: only if its flat colour is clearly off (a shading)
            sel = region & flat
            if not sel.any() or np.linalg.norm(lab[sel] - centers[comp_label[members[0]]], axis=1).mean() <= SHADED_DE:
                continue
        if not _soft_inside(region, mag, upscale):
            continue
        tried += 1
        g, fit_g, _ = fit_gradient(rgb, lab, region, flat, lab[region].mean(0),
                                   fit_delta=REGION_FIT_DE, min_fit=REGION_MIN_FIT, flat_check=False,
                                   max_travel=REGION_MAX_TRAVEL)
        if g is None or not _beats_bands(g, region, flat, lab, labels, centers):
            continue
        k = len(new_centers)
        out[region] = k
        new_centers.append(lab[region].mean(0).astype(np.float32))
        gradients[k] = g
        merged += 1
    if not merged:
        return None
    return out, np.array(new_centers, np.float32), gradients, {"gradient_regions": merged,
                                                               "gradient_regions_tried": tried}
