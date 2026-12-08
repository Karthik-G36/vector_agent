"""
Palette extraction for flat-colour artwork (logos, icons, clip art).

Why this exists
---------------
Raster logos are almost never truly flat: every edge carries anti-aliasing,
resampling or JPEG "halo" pixels whose colours lie *between* the two colours
they separate (navy | lavender | white). A pixel-count–weighted quantizer
(PIL median cut) then spends its palette on six near-identical navies while
lumping a small but real colour (a yellow bar) together with the halo pixels.
The tracer turns those halo colours into a visible outline band around every
shape, and the real accent colour comes out muddy.

Approach (CIELAB, perceptual distances)
---------------------------------------
1. Estimate the palette only from *flat* pixels — pixels whose 5x5
   neighbourhood barely changes colour. Edge/halo pixels are excluded, so they
   cannot create palette entries.
2. k-means in LAB, then merge centres closer than MERGE_DELTA_E (JPEG noise
   splits one ink into several clusters) and drop clusters too small to matter.
   Colours that exist only in thin strokes (no flat pixels) are recovered from
   pixels that no palette colour or two-colour blend explains.
3. Assign every pixel. Pixels close to a palette colour take it. Every other
   pixel is modelled as an anti-aliased blend of two colours present within a
   few pixels (fitted in RGB, where resampling mixes colours, with up to 30 %
   ringing overshoot) and goes to the nearer end of that blend — the 50 %
   point of the ramp, i.e. the true sub-pixel edge. A navy/white halo pixel
   therefore becomes navy or white, never an unrelated colour (a dark grey
   elsewhere) that happens to be numerically closer.
4. Dissolve palette entries that are thin bands (no solid body) and either
   lie between two neighbouring colours (a halo band) or match the lightness
   of a larger neighbour while differing mostly in hue (JPEG chroma bleed).
   Small components must "earn their place": a component is dissolved when
   the colour error it removes is smaller than the cost of its outline
   (JPEG droplets go, full stops and letter counters stay).
5. (analyze_image) Absorb specks and smooth staircase edges on the label map.

`is_flat_art` tells callers whether snapping the image to this palette is
safe. Photos and gradients fit a small palette poorly; snapping them would
posterize, so callers leave them alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MAX_COLORS = 16            # hard cap on palette size
_KMEANS_K = 24             # initial clusters (merged down afterwards)
MERGE_DELTA_E = 10.0       # centres closer than this are the same ink
_FLAT_RANGE = 7.0          # max LAB channel range in a 5x5 window for a "flat" pixel
_FLAT_WINDOW = 5
_MIN_CLUSTER_SHARE = 0.0005    # of flat pixels — smaller clusters are noise
_MAX_SAMPLES = 250_000

# Transition (anti-alias / halo) detection
_THIN_ERODE_ITER = 2       # 3x3 erosions; bands up to ~4 px wide vanish
_THIN_CORE_FRAC = 0.2      # < 20 % of the pixels survive erosion -> "thin"
_BETWEEN_MAX_DIST = 0.25   # distance to the A-B segment, as a fraction of |AB|
_BETWEEN_MIN_DIST = 8.0    # ... but always allow at least this many ΔE
_NEIGHBOUR_MIN_SHARE = 0.1
_SHADOW_DELTA_E = 25.0     # a thin band this close (chroma-discounted) to a LARGER
                           # neighbour is an artefact (JPEG chroma bleed, ringing)
_SHADOW_CHROMA_WEIGHT = 0.5  # JPEG stores chroma at half resolution: bleed shifts hue
                             # but keeps lightness, so chroma differences count half

# Edge-pixel assignment: pixels this close to a palette colour simply take it;
# the rest are fitted as a blend of two colours present nearby (see _assign_local).
_ANCHOR_DELTA_E = 6.0

# Component-level fringe clean-up (see _clean_fringe): a THIN component that is
# SANDWICHED between two other colours is a halo / colour-bleed artefact when its
# pixels are explained by a blend of those two colours (or it is a chroma shadow
# of one of them). Text and lines on a plain background have one neighbour
# colour and are never touched.
_FRINGE_MAX_RESID = 12.0   # mean blend residual (dE) for a halo band
_FRINGE_MARGIN = 4.0       # blend must explain the band nearly as well as its own colour
_SANDWICH_SHARE = 0.25     # each neighbour must touch this share of the band's pixels

# "Earn your place" (see _dissolve_unearned): a small component is kept only if
# the colour error it removes outweighs the boundary it adds — a Potts energy
# (colour error + beta * boundary length) evaluated for dissolving the whole
# component. JPEG droplets (colour noise at an edge) remove almost no error and
# dissolve; a full stop or a letter counter removes a lot and stays. Measured on
# a JPEG logo: droplets -20..+3 dE per pixel, real features +57..+78.
_EARN_BETA = 10.0            # dE per boundary edge, per SOURCE pixel of edge length
_EARN_MAX_SOURCE_PX = 100    # only components up to this many source pixels are tested
_EARN_MIN_BORDER_SHARE = 0.2 # a colour must make up this share of the border to absorb it
_SOLID_CORE_SOURCE_PX = 1.0  # a component with a uniform core this far (source px) inside its edge is solid

# Region colour consistency (see _unify_small_regions): a small connected
# shape — a letter, an icon — made of two SIMILAR palette colours is one ink
# whose colour lies between them; it gets the single colour nearest its mean.
_UNIFY_DELTA_E = 45.0      # colours closer than this may be one ink split in two
_UNIFY_MAX_SHARE = 0.003   # only regions up to this share of the image (letters, icons)
_UNIFY_MIN_PX = 2000
_UNIFY_MIN_BG_TOUCH = 0.1  # a letter in the other shade touches the word's background along at
                           # least this share of its edge; a counter (enclosed by ink) does not
_UNIFY_GRAPHIC_SHARE = 0.005   # a colour with this share of the image outside all word boxes is a
                                # graphic's colour: its patches in a word are never repainted
_UNIFY_MIN_LETTER_BORDER = 0.9  # ...and at least this share of its edge is background or ink: a
                                # letter sits on the background, a highlight band borders other
                                # highlight colours

# Sub-pixel feature recovery (see _recover_thin_features): a thin streak that is
# clearly lighter than the shape around it (the counter of a small 'e') or
# clearly darker than the area around it (a faint hairline) is kept even when it
# never crosses the 50 % point of its anti-alias ramp.
_THIN_CONTRAST = 0.35      # share of the lightness gap the streak must reach
_THIN_MIN_DL = 20.0        # colours must differ this much in lightness
_THIN_FAINT_CONTRAST = 0.5 # ... for a hairline with no ink pixel nearby (it takes the darkest ink)
_THIN_HYSTERESIS = 0.6    # a dark hairline continues through pixels down to this share of the threshold
_THIN_LINE_MIN_DL = 40.0  # hysteresis / faint-line recovery only for a line this much darker than its area
_THIN_MIN_RESPONSE = 12.0 # ... and never through pixels less than this much darker (JPEG noise)

# Missing-colour recovery: thin strokes (hairlines, line art, small text) have
# no flat pixels, so step 1 never samples their colour. Non-flat pixels that no
# palette colour or two-colour blend explains are clustered into new entries.
_MISSING_DELTA_E = 15.0    # residual above which a pixel is "unexplained"
_MISSING_MIN_SHARE = 0.001 # unexplained cluster must cover this share of the image
_MISSING_CORE_DELTA_E = 8.0  # ...with that many pixels this close to its colour: a real
                             # stroke has a solid core, JPEG chroma noise is diffuse

# Small solid patches (see _recover_patches): a cartoon's eye whites and irises.
_PATCH_DELTA_E = 10.0      # flat pixels this far from every colour and blend are unexplained
_PATCH_MIN_SOURCE_PX = 5   # a compact uniform blob of at least this many SOURCE pixels is a real colour
_PATCH_BLEND_DIST = 12.0   # ...unless it lies within this of the line between two colours (a blend):
                           # measured: red fading into black 10.3, real irises / a 2nd yellow 15-18
_TRANSITION_MAX_FLAT = 0.05  # a colour with this share of flat pixels has a solid body: never a band
                             # (measured: blend colours 0.000, a 1-px outline 0.002, eye whites 0.20, irises 0.10)

# Off-white / off-black inks (JPEG paper tone, #f9f9f8) snap to pure white / black.
_PURE_SNAP_DELTA_E = 4.0

# Flat-art classification
# Measured on 21 samples: flat logos 0.96-1.00, gradient/photo artwork 0.52-0.58.
_FIT_DELTA_E = 4.0         # a flat pixel "fits" when this close to its palette colour
_MIN_FIT = 0.9             # fraction of flat pixels that must fit
_MIN_FLAT_SHARE = 0.25     # flat pixels must be at least this share of the image


@dataclass
class Palette:
    colors_rgb: np.ndarray          # (K, 3) uint8, sorted by area, largest first
    colors_lab: np.ndarray          # (K, 3) float32
    labels: np.ndarray              # (H, W) int16 index into colors; -1 = transparent
    areas: np.ndarray               # (K,) pixel count per colour
    is_flat_art: bool
    stats: dict = field(default_factory=dict)
    gradients: dict = field(default_factory=dict)   # colour index -> gradients.Gradient (shaded region)

    def snapped_rgb(self, fill=(255, 255, 255)) -> np.ndarray:
        """Image with every opaque pixel replaced by its palette colour."""
        out = np.empty(self.labels.shape + (3,), dtype=np.uint8)
        out[:] = np.asarray(fill, dtype=np.uint8)
        opaque = self.labels >= 0
        out[opaque] = self.colors_rgb[self.labels[opaque]]
        return out

    def describe(self) -> str:
        cols = ", ".join("#{:02x}{:02x}{:02x}".format(*c) for c in self.colors_rgb)
        kind = "flat-colour art" if self.is_flat_art else "continuous-tone (not snapped)"
        if self.gradients:
            kind += f" with {len(self.gradients)} gradient fill(s)"
        fit = f"fit={self.stats.get('fit', 0):.3f}"
        if "gradient_fit" in self.stats:
            fit += f" (with gradients {self.stats['gradient_fit']:.3f})"
        return f"{len(self.colors_rgb)} colours [{cols}] — {kind}; {fit} flat={self.stats.get('flat_share', 0):.2f}"


# ── colour conversions ────────────────────────────────────────────────────────

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB (..., 3) -> float32 LAB (L 0-100, a/b ~ -128..127)."""
    shape = rgb.shape
    flat = rgb.reshape(-1, 1, 3).astype(np.float32) / 255.0
    return cv2.cvtColor(flat, cv2.COLOR_RGB2Lab).reshape(shape)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    shape = lab.shape
    rgb = cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8).reshape(shape)


def _lab_to_rgb_f(lab: np.ndarray) -> np.ndarray:
    """LAB (N, 3) -> float RGB 0..255 (N, 3), unrounded."""
    rgb = cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(rgb.reshape(-1, 3) * 255.0, 0, 255)


def _rgb_f_to_lab(rgb: np.ndarray) -> np.ndarray:
    """float RGB 0..255 (N, 3) -> LAB (N, 3)."""
    return cv2.cvtColor((rgb.reshape(-1, 1, 3) / 255.0).astype(np.float32), cv2.COLOR_RGB2Lab).reshape(-1, 3)


_OVERSHOOT = 0.3   # resampling (Lanczos/bicubic) ringing overshoots a blend by up to ~30 %


def _blend_fit(p_lab: np.ndarray, p_rgb: np.ndarray, a_rgb: np.ndarray, b_rgb: np.ndarray,
               lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Model pixels as a blend a + t*(b - a). Anti-aliasing and resampling mix
    colours in (gamma-encoded) RGB, so t is fitted in RGB; the residual is the
    perceptual (LAB) distance to the fitted blend (clipped to the RGB gamut,
    as overshoot is). Returns (t, residual).
    """
    ab = b_rgb - a_rgb
    denom = float(ab @ ab)
    if denom == 0:
        return np.zeros(len(p_lab), np.float32), np.linalg.norm(p_lab - _rgb_f_to_lab(a_rgb[None]), axis=1)
    tt = np.clip((p_rgb - a_rgb) @ ab / denom, lo, hi).astype(np.float32)
    blend = np.clip(a_rgb[None, :] + tt[:, None] * ab[None, :], 0, 255)
    return tt, np.linalg.norm(p_lab - _rgb_f_to_lab(blend), axis=1)


# ── helpers ───────────────────────────────────────────────────────────────────

def _flat_mask(lab: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    kernel = np.ones((_FLAT_WINDOW, _FLAT_WINDOW), np.uint8)
    rng = np.zeros(lab.shape[:2], np.float32)
    for c in range(3):
        ch = np.ascontiguousarray(lab[:, :, c])
        rng = np.maximum(rng, cv2.dilate(ch, kernel) - cv2.erode(ch, kernel))
    # Transparent neighbours must not make an opaque edge pixel look flat.
    opaque_core = cv2.erode(opaque.astype(np.uint8), kernel).astype(bool)
    return (rng < _FLAT_RANGE) & opaque_core


def _nearest(points: np.ndarray, centers: np.ndarray, chunk: int = 262_144) -> tuple[np.ndarray, np.ndarray]:
    """Index of and distance to the nearest centre for each point (N, 3)."""
    idx = np.empty(len(points), np.int16)
    dist = np.empty(len(points), np.float32)
    c2 = (centers ** 2).sum(1)
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        d2 = (p ** 2).sum(1)[:, None] - 2.0 * p @ centers.T + c2[None, :]
        i = d2.argmin(1)
        idx[s:s + chunk] = i
        dist[s:s + chunk] = np.sqrt(np.maximum(d2[np.arange(len(p)), i], 0))
    return idx, dist


def _merge_close(centers: np.ndarray, weights: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    centers = centers.astype(np.float64).copy()
    weights = weights.astype(np.float64).copy()
    while len(centers) > 1:
        d = np.linalg.norm(centers[:, None] - centers[None], axis=2)
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= threshold:
            break
        w = weights[i] + weights[j]
        centers[i] = (centers[i] * weights[i] + centers[j] * weights[j]) / max(w, 1e-9)
        weights[i] = w
        centers = np.delete(centers, j, axis=0)
        weights = np.delete(weights, j)
    return centers.astype(np.float32), weights


def _lloyd(samples: np.ndarray, centers: np.ndarray, iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    for _ in range(iters):
        idx, _ = _nearest(samples, centers)
        counts = np.bincount(idx, minlength=len(centers)).astype(np.float64)
        new = centers.copy()
        for k in range(len(centers)):
            if counts[k] > 0:
                new[k] = samples[idx == k].mean(0)
        centers = new
    idx, _ = _nearest(samples, centers)
    return centers, np.bincount(idx, minlength=len(centers)).astype(np.float64)


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ab = b - a
    denom = float(ab @ ab)
    if denom == 0:
        return float(np.linalg.norm(p - a)), 0.0
    t = float((p - a) @ ab) / denom
    proj = a + np.clip(t, 0, 1) * ab
    return float(np.linalg.norm(p - proj)), t


def _fit_blends(pts: np.ndarray, pts_rgb: np.ndarray, avail: np.ndarray, centers: np.ndarray,
                centers_rgb: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best single colour or two-colour blend among the available colours per pixel."""
    k_count = len(centers)
    best = np.full(len(pts), np.inf, np.float32)
    for k in range(k_count):                                 # single colours
        idx = np.flatnonzero(avail[:, k])
        d = np.linalg.norm(pts[idx] - centers[k], axis=1)
        better = d < best[idx]
        best[idx[better]] = d[better]
        out[idx[better]] = k
    for i in range(k_count):                                 # two-colour blends
        for j in range(i + 1, k_count):
            idx = np.flatnonzero(avail[:, i] & avail[:, j])
            if len(idx) == 0:
                continue
            tt, resid = _blend_fit(pts[idx], pts_rgb[idx], centers_rgb[i], centers_rgb[j],
                                   -_OVERSHOOT, 1.0 + _OVERSHOOT)
            better = resid < best[idx]
            sel = idx[better]
            best[sel] = resid[better]
            out[sel] = np.where(tt[better] < 0.5, i, j)
    return out, best


def _assign_local(lab: np.ndarray, rgb: np.ndarray, opaque: np.ndarray,
                  centers: np.ndarray, radius: int) -> np.ndarray:
    """
    Label every opaque pixel.

    Pixels within _ANCHOR_DELTA_E of a palette colour take it. Every other
    pixel is modelled as either a single colour or an anti-aliased BLEND of two
    colours, choosing among the colours that occur within `radius` px —
    including the pixel's OWN nearest colour, so an isolated stroke of small
    text can never be replaced by its background. A blended pixel goes to the
    nearer end of its blend (the 50 % point of the anti-alias ramp = the true
    sub-pixel edge). Halo pixels between navy and white therefore become navy
    or white; whatever fringe survives is removed per component by
    _clean_fringe.
    """
    h, w = opaque.shape
    k_count = len(centers)
    labels = np.full((h, w), -1, np.int16)
    dist = np.full((h, w), np.inf, np.float32)
    labels[opaque], dist[opaque] = _nearest(lab[opaque].astype(np.float32), centers)
    loose = opaque & (dist > _ANCHOR_DELTA_E)
    if not loose.any() or k_count < 2:
        return labels

    window = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    pts = lab[loose].astype(np.float32)                      # (N, 3)
    pts_rgb = rgb[loose].astype(np.float32)
    centers_rgb = _lab_to_rgb_f(centers)
    avail = np.empty((len(pts), k_count), bool)
    for k in range(k_count):
        avail[:, k] = cv2.dilate((labels == k).astype(np.uint8), window)[loose].astype(bool)

    out, _ = _fit_blends(pts, pts_rgb, avail, centers, centers_rgb, labels[loose].copy())
    labels[loose] = out
    return labels


def _clean_fringe(labels: np.ndarray, lab: np.ndarray, rgb: np.ndarray,
                  centers: np.ndarray, upscale: float) -> np.ndarray:
    """
    Remove halo / colour-bleed artefacts per connected component.

    A component of colour k is an artefact when it is
      - thin (nothing survives an erosion of ~1.5*upscale px), and
      - sandwiched: two other colours A and B each touch >= 25 % of it, and
      - either its pixels are explained by an A-B blend about as well as by
        k itself (anti-alias / JPEG halo band), or k is a chroma shadow of A
        or B (same lightness, hue shifted — JPEG chroma subsampling), or the
        band is a HAIRLINE (about one source pixel wide): at that width a
        band between two colours is edge blending whatever its colour (the
        grey edge pixels a JPEG puts around navy letters).
    Its pixels are then re-assigned to A or B (blend: by the side of the 50 %
    point; shadow: to the colour it shadows). Real thin features — text and
    hairlines on a plain background (one neighbour), or an outline whose
    colour is not a blend of its neighbours — are kept.
    """
    k_count = len(centers)
    if k_count < 3:
        return labels
    k3 = np.ones((3, 3), np.uint8)
    erode_iter = max(1, int(round(1.5 * upscale)))
    hair_iter = max(1, int(round(0.5 * upscale)))
    centers_rgb = _lab_to_rgb_f(centers)
    weight = np.array([1.0, _SHADOW_CHROMA_WEIGHT, _SHADOW_CHROMA_WEIGHT], np.float32)
    near = None  # dilated masks per label, computed on first need
    out = labels.copy()
    flat_lab = lab.reshape(-1, 3)
    flat_rgb = rgb.reshape(-1, 3)

    for k in range(k_count):
        mask = (labels == k).astype(np.uint8)
        n, comp = cv2.connectedComponents(mask, connectivity=8)
        if n <= 1:
            continue
        area = np.bincount(comp.ravel(), minlength=n)
        core = cv2.erode(mask, k3, iterations=erode_iter).astype(bool)
        thin = np.bincount(comp[core], minlength=n) == 0
        thin[0] = False
        hair_core = cv2.erode(mask, k3, iterations=hair_iter).astype(bool)
        hair = thin & (np.bincount(comp[hair_core], minlength=n) == 0)
        if not thin.any():
            continue
        if near is None:
            near = [cv2.dilate((labels == j).astype(np.uint8), k3, iterations=2).astype(bool)
                    for j in range(k_count)]
        tmask = thin[comp]
        share = np.zeros((k_count, n), np.float64)
        for j in range(k_count):
            if j != k:
                share[j] = np.bincount(comp[tmask & near[j]], minlength=n) / np.maximum(area, 1)
        order = np.argsort(-share, axis=0)
        a_of, b_of = order[0], order[1]
        cols = np.arange(n)
        sandwiched = (thin & (share[a_of, cols] >= _SANDWICH_SHARE)
                      & (share[b_of, cols] >= _SANDWICH_SHARE))
        if not sandwiched.any():
            continue

        pix = np.flatnonzero(sandwiched[comp].ravel())
        cid = comp.ravel()[pix]
        p_lab = flat_lab[pix].astype(np.float32)
        p_rgb = flat_rgb[pix].astype(np.float32)
        own = np.linalg.norm(p_lab - centers[k], axis=1)
        resid = np.empty(len(pix), np.float32)
        tt = np.empty(len(pix), np.float32)
        pair_key = a_of[cid] * k_count + b_of[cid]
        for key in np.unique(pair_key):
            sel = pair_key == key
            ai, bi = divmod(int(key), k_count)
            tt[sel], resid[sel] = _blend_fit(p_lab[sel], p_rgb[sel], centers_rgb[ai], centers_rgb[bi],
                                             -_OVERSHOOT, 1.0 + _OVERSHOOT)
        cnt = np.maximum(np.bincount(cid, minlength=n), 1)
        mean_resid = np.bincount(cid, weights=resid, minlength=n) / cnt
        mean_own = np.bincount(cid, weights=own, minlength=n) / cnt
        blend_ok = (mean_resid <= _FRINGE_MAX_RESID) & (mean_resid <= mean_own + _FRINGE_MARGIN)

        d_a = np.linalg.norm((centers[a_of] - centers[k]) * weight, axis=1)
        d_b = np.linalg.norm((centers[b_of] - centers[k]) * weight, axis=1)
        shadow_to = np.where(d_a <= d_b, a_of, b_of)
        shadow_ok = np.minimum(d_a, d_b) < _SHADOW_DELTA_E

        new = np.full(len(pix), -2, np.int32)
        by_blend = blend_ok[cid]
        new[by_blend] = np.where(tt[by_blend] < 0.5, a_of[cid][by_blend], b_of[cid][by_blend])
        by_shadow = ~by_blend & shadow_ok[cid]
        new[by_shadow] = shadow_to[cid][by_shadow]
        by_hair = ~by_blend & ~by_shadow & hair[cid]
        new[by_hair] = np.where(tt[by_hair] < 0.5, a_of[cid][by_hair], b_of[cid][by_hair])
        change = new >= 0
        out.reshape(-1)[pix[change]] = new[change]
    return out


def _label_costs(p_lab: np.ndarray, p_rgb: np.ndarray, cand: list[int],
                 centers: np.ndarray, centers_rgb: np.ndarray) -> np.ndarray:
    """
    (N, len(cand)) cost of each pixel TAKING each candidate label: the residual
    of its best explanation in which it is at least half that colour — the
    colour itself, or an anti-aliased blend with another candidate (t <= 0.5,
    with ringing overshoot on the own side). Chroma counts half: JPEG stores
    chroma at half resolution, so colour noise at edges is mostly chroma.
    """
    weight = np.array([1.0, _SHADOW_CHROMA_WEIGHT, _SHADOW_CHROMA_WEIGHT], np.float32)
    cost = np.empty((len(p_lab), len(cand)), np.float32)
    for a, ka in enumerate(cand):
        best = np.linalg.norm((p_lab - centers[ka]) * weight, axis=1)
        for kb in cand:
            if kb == ka:
                continue
            ab = centers_rgb[kb] - centers_rgb[ka]
            denom = float(ab @ ab)
            if denom == 0:
                continue
            tt = np.clip((p_rgb - centers_rgb[ka]) @ ab / denom, -_OVERSHOOT, 0.5)
            blend = np.clip(centers_rgb[ka][None, :] + tt[:, None] * ab[None, :], 0, 255)
            best = np.minimum(best, np.linalg.norm((p_lab - _rgb_f_to_lab(blend)) * weight, axis=1))
        cost[:, a] = best
    return cost


def _boundary_edges(win: np.ndarray) -> int:
    """Number of 4-neighbour pixel pairs with different labels."""
    return int((win[:, 1:] != win[:, :-1]).sum() + (win[1:] != win[:-1]).sum())


def _dissolve_unearned(labels: np.ndarray, lab: np.ndarray, rgb: np.ndarray,
                       centers: np.ndarray, upscale: float) -> np.ndarray:
    """
    Dissolve small components that do not earn their place.

    For every component up to _EARN_MAX_SOURCE_PX source pixels, compare the
    energy  E = sum(colour cost of each pixel's label) + beta * boundary edges
    of keeping it with the energy of dissolving it, where each of its pixels
    takes the neighbouring label that explains it best (as a colour or an edge
    blend of two neighbours). Dissolve when that is cheaper.

    A JPEG droplet — a grey speck where navy text meets white — is explained
    as well by a navy/white edge blend, so dissolving it costs almost nothing
    and saves its whole outline. A full stop, an umlaut or a letter counter
    contrasts strongly with its surroundings; removing it would cost far more
    colour error than its outline costs, so it stays. Unlike an area threshold,
    the decision depends on contrast, not only on size.
    """
    k_count = len(centers)
    if k_count < 2:
        return labels
    beta = _EARN_BETA * upscale                    # boundary length grows with upscale
    max_area = int(_EARN_MAX_SOURCE_PX * upscale * upscale)
    centers_rgb = _lab_to_rgb_f(centers)
    k3 = np.ones((3, 3), np.uint8)
    h, w = labels.shape
    out = labels.copy()
    areas = np.bincount(labels[labels >= 0].astype(np.int64), minlength=k_count)
    # A solid patch (eye white, iris) has a uniform core away from its edge;
    # JPEG ringing / a droplet is a thin band along an edge.
    flat = _flat_mask(lab, labels >= 0)
    core_r = max(1, int(round(_SOLID_CORE_SOURCE_PX * upscale)))
    core_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * core_r + 1, 2 * core_r + 1))
    min_core = max(4, int(round((_SOLID_CORE_SOURCE_PX * upscale) ** 2)))
    # Smallest first, across all colours: a one-pixel speck of a stray colour
    # must dissolve before a droplet next to it can merge INTO it.
    small = []
    for k in range(k_count):
        n, comp, stats, _ = cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), connectivity=8)
        for i in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= max_area):
            if i == 0:
                continue
            x, y, bw, bh = (int(v) for v in stats[i, :4])
            x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(w, x + bw + 1), min(h, y + bh + 1)
            small.append((int(stats[i, cv2.CC_STAT_AREA]), k, x0, y0, x1, y1, comp[y0:y1, x0:x1] == i))
    small.sort(key=lambda c: c[0])
    for _, k, x0, y0, x1, y1, own in small:
        win = out[y0:y1, x0:x1]
        m = own & (win == k)
        if not m.any():
            continue
        ring = cv2.dilate(m.astype(np.uint8), k3).astype(bool) & ~m
        nb = win[ring]
        nb = nb[(nb >= 0) & (nb != k)]
        if not len(nb):
            continue
        # Only established inks that really surround the component can absorb
        # it — not a stray pixel that happens to touch it, and not a palette
        # entry that exists only in a few blended pixels (the counter of a tiny
        # letter, blurred into a mix of two inks).
        ids, counts = np.unique(nb, return_counts=True)
        cand = [int(v) for v, c in zip(ids, counts)
                if c >= _EARN_MIN_BORDER_SHARE * len(nb) and areas[v] >= max_area]
        if not cand:
            continue
        core = cv2.erode(np.pad(m, 1).astype(np.uint8), core_k)[1:-1, 1:-1].astype(bool) & flat[y0:y1, x0:x1]
        if (core.sum() >= min_core
                and min(np.linalg.norm(centers[k] - centers[c]) for c in cand) >= _PATCH_DELTA_E):
            continue                       # a solid patch of a distinct colour, not ringing
        p_lab = lab[y0:y1, x0:x1][m].astype(np.float32)
        p_rgb = rgb[y0:y1, x0:x1][m].astype(np.float32)
        keep = _label_costs(p_lab, p_rgb, [k] + cand, centers, centers_rgb)[:, 0]
        merge = _label_costs(p_lab, p_rgb, cand, centers, centers_rgb)
        trial = win.copy()
        trial[m] = np.asarray(cand, np.int16)[np.argmin(merge, axis=1)]
        e_keep = float(keep.sum()) + beta * _boundary_edges(win)
        e_dissolve = float(merge.min(axis=1).sum()) + beta * _boundary_edges(trial)
        if e_dissolve < e_keep:
            win[...] = trial
    return out


def _similar_groups(centers: np.ndarray, threshold: float) -> list[list[int]]:
    """Groups of palette colours connected by distances below threshold."""
    k_count = len(centers)
    parent = list(range(k_count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(k_count):
        for j in range(i + 1, k_count):
            if np.linalg.norm(centers[i] - centers[j]) < threshold:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(k_count):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def _unify_small_regions(labels: np.ndarray, lab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    One colour per small shape. Small text is often printed in an ink between
    two palette colours (dark olive between black and olive); per-pixel
    nearest-colour then paints each letter half black, half olive. Every small
    connected region built from colours of one similarity group is given the
    group colour nearest the region's mean colour. Large regions (a black tree
    on an olive brush stroke) are left alone.
    """
    groups = _similar_groups(centers, _UNIFY_DELTA_E)
    if not groups:
        return labels
    max_area = max(_UNIFY_MIN_PX, int(_UNIFY_MAX_SHARE * labels.size))
    out = labels.copy()
    flat_lab = lab.reshape(-1, 3)
    for group in groups:
        member = np.isin(labels, group)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(member.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        small = stats[:, cv2.CC_STAT_AREA] <= max_area
        small[0] = False
        if not small.any():
            continue
        pix = np.flatnonzero((small[comp] & member).ravel())
        cid = comp.ravel()[pix]
        # Mean over the region's confident pixels (close to their own colour);
        # anti-aliased edge pixels would drag it towards the background.
        own = np.linalg.norm(flat_lab[pix] - centers[labels.reshape(-1)[pix]], axis=1)
        wgt = (own <= 15.0).astype(np.float64)
        none = np.bincount(cid, weights=wgt, minlength=n) == 0
        wgt[none[cid]] = 1.0
        cnt = np.maximum(np.bincount(cid, weights=wgt, minlength=n), 1e-9)
        mean = np.stack([np.bincount(cid, weights=flat_lab[pix, c] * wgt, minlength=n) / cnt
                         for c in range(3)], 1)
        g = np.asarray(group)
        d = np.linalg.norm(mean[:, None, :] - centers[g][None, :, :], axis=2)   # (n, |g|)
        target = g[np.argmin(d, axis=1)]
        out.reshape(-1)[pix] = target[cid]
    return out


def _recover_thin_features(labels: np.ndarray, lab: np.ndarray, centers: np.ndarray,
                           upscale: float) -> np.ndarray:
    """
    Keep sub-pixel features that the 50 % rule erases. A morphological top-hat
    on lightness finds streaks narrower than ~2 source pixels that are lighter
    than their surroundings (letter counters, gaps between letters); a
    black-hat finds darker ones (hairlines). Where such a streak reaches
    _THIN_CONTRAST of the lightness gap to a lighter (darker) colour present
    nearby, it takes that colour.
    """
    k_count = len(centers)
    if k_count < 2:
        return labels
    size = max(3, 2 * int(round(upscale)) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    light = np.ascontiguousarray(lab[:, :, 0], dtype=np.float32)
    raw_light = light
    transparent = labels < 0
    if transparent.any() and not transparent.all():
        # Transparent pixels store arbitrary RGB (black): a dark outline along
        # the edge of a transparent image would have no lighter side and never
        # be found. Give them the lightness of the nearest opaque pixel — the
        # outline still has the body on its inner side; a light shape's own
        # edge sees only itself.
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(transparent, return_indices=True)
        light = np.ascontiguousarray(light[iy, ix])
    tophat = light - cv2.morphologyEx(light, cv2.MORPH_OPEN, kernel)
    blackhat = cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel) - light
    lum = centers[:, 0]
    window = np.ones((size + 2, size + 2), np.uint8)
    out = labels.copy()
    best_gap = np.full(labels.shape, np.inf, np.float32)
    darkest = int(np.argmin(lum))
    body_iter = max(1, int(round(upscale / 2)))
    near_body = {j: cv2.dilate((labels == j).astype(np.uint8), np.ones((3, 3), np.uint8),
                               iterations=body_iter).astype(bool) for j in range(k_count)}
    for j in range(k_count):
        near_j = cv2.dilate((labels == j).astype(np.uint8), window).astype(bool)
        for k in range(k_count):
            gap = float(lum[j] - lum[k])
            if abs(gap) < _THIN_MIN_DL:
                continue
            response = tophat if gap > 0 else blackhat
            cand = (labels == k) & near_j & (response >= _THIN_CONTRAST * abs(gap)) & (abs(gap) < best_gap)
            strong_line = gap < 0 and abs(gap) >= _THIN_LINE_MIN_DL
            if strong_line and cand.any():
                # Hysteresis: a hairline's darkness varies along it, so a single
                # threshold leaves a dashed line. Grow the strong pixels along
                # connected weaker ones (down to _THIN_HYSTERESIS of the threshold).
                # Only for a clearly dark line (gap >= _THIN_LINE_MIN_DL): on red
                # JPEG text the gap to a navy ink is ~20 and JPEG dips of ~10 inside
                # the letters would grow into navy specks.
                weak_t = max(_THIN_HYSTERESIS * _THIN_CONTRAST * abs(gap), _THIN_MIN_RESPONSE)
                # Grow only AWAY from the ink's existing shapes: bridging the gaps
                # of a dashed hairline is the point; spreading into the soft rim
                # of a letter that is already that ink would thicken it.
                weak = ((labels == k) & near_j & ~near_body[j] & (response >= weak_t)
                        & (lum[k] - raw_light >= weak_t) & (abs(gap) < best_gap))
                cand = _seeded(weak, cand)
            if j == darkest and strong_line:
                # A faint hairline (1 source px, never reaching its ink anywhere
                # along it: the face lines of a small cartoon) has no ink pixel
                # nearby to copy; it takes the darkest ink — the line colour —
                # when it is clearly dark (stricter contrast).
                strong_t = max(_THIN_FAINT_CONTRAST * abs(gap), 2 * _THIN_MIN_RESPONSE)
                # The line must be darker than ITS OWN colour, not only than the
                # brightest pixel nearby: a thin orange stroke next to white is
                # "dark" against the white but is simply orange.
                strong = ((labels == k) & ~near_j & (blackhat >= strong_t)
                          & (lum[k] - raw_light >= strong_t) & (abs(gap) < best_gap))
                if strong.any():
                    weak_t = max(_THIN_HYSTERESIS * strong_t, _THIN_MIN_RESPONSE)
                    weak = ((labels == k) & (blackhat >= weak_t) & (lum[k] - raw_light >= weak_t)
                            & (abs(gap) < best_gap))
                    cand |= _seeded(weak, strong)
            out[cand] = j
            best_gap[cand] = abs(gap)
    return out


def _seeded(weak: np.ndarray, strong: np.ndarray) -> np.ndarray:
    """Connected parts of `weak` that contain a `strong` pixel (hysteresis)."""
    n, comp = cv2.connectedComponents((weak | strong).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(comp[strong])] = True
    keep[0] = False
    return keep[comp]


def _label(lab: np.ndarray, rgb: np.ndarray, opaque: np.ndarray, centers: np.ndarray,
           upscale: float, dissolve: bool = True, protected=()) -> np.ndarray:
    """
    dissolve: run _dissolve_unearned. Off while the palette itself is being
    decided — the transition-band test (_find_transitions) must see the raw
    halo pixels, otherwise a halo colour no longer looks like a thin band and
    survives as a duplicate ink.
    protected: colours of verified solid patches (_recover_patches). The
    clean-up steps below are built for halos and droplets; a 2-source-px blue
    iris between a white eye and a black pupil looks like a white/black halo
    to them. Pixels first assigned a protected colour keep it.
    """
    radius = int(np.clip(round(2 * upscale + 1), 3, 9))
    labels = _assign_local(lab, rgb, opaque, centers, radius)
    keep = np.isin(labels, list(protected)) if protected else None
    first = labels.copy() if keep is not None else None
    labels = _clean_fringe(labels, lab, rgb, centers, upscale)
    if dissolve:
        labels = _dissolve_unearned(labels, lab, rgb, centers, upscale)
    labels = _recover_thin_features(labels, lab, centers, upscale)
    labels[~opaque] = -1
    labels = _unify_small_regions(labels, lab, centers)
    if keep is not None:
        labels[keep] = first[keep]
    return labels


def _mix_residual(pts: np.ndarray, pts_rgb: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    Distance from each point to the nearest palette colour or two-colour blend.
    Blends may overshoot either end by _OVERSHOOT (ringing next to edges makes
    pixels darker than the dark ink / lighter than the light one).
    """
    centers_rgb = _lab_to_rgb_f(centers)
    best = np.full(len(pts), np.inf, np.float32)
    for k in range(len(centers)):
        best = np.minimum(best, np.linalg.norm(pts - centers[k], axis=1))
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            _, resid = _blend_fit(pts, pts_rgb, centers_rgb[i], centers_rgb[j], -_OVERSHOOT, 1.0 + _OVERSHOOT)
            best = np.minimum(best, resid)
    return best


def _recover_missing(lab: np.ndarray, rgb: np.ndarray, opaque: np.ndarray, flat: np.ndarray,
                     centers: np.ndarray, max_colors: int) -> np.ndarray:
    """Add palette entries for colours present only in thin (non-flat) features."""
    sel = opaque & ~flat
    pts, pts_rgb = lab[sel], rgb[sel]
    if len(pts) == 0:
        return centers
    if len(pts) > _MAX_SAMPLES:
        pick = np.random.default_rng(1).choice(len(pts), _MAX_SAMPLES, replace=False)
        pts, pts_rgb = pts[pick], pts_rgb[pick]
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    pts_rgb = np.ascontiguousarray(pts_rgb, dtype=np.float32)
    scale = int(opaque.sum()) / max(1, int((opaque & ~flat).sum()))   # sample -> image px
    min_count = _MISSING_MIN_SHARE * int(opaque.sum()) / scale

    # One colour per round: a thin stroke is almost entirely anti-aliased, so its
    # pixels form a fan of blends (ink+white, ink+navy, ...). Adding the MOST
    # distinct cluster first (the pure ink) lets the blend model explain the
    # rest of the fan in the next round instead of adding every shade.
    for _ in range(6):
        if len(centers) >= max_colors:
            break
        resid = _mix_residual(pts, pts_rgb, centers)
        hit = resid > _MISSING_DELTA_E
        if hit.sum() < max(20, min_count):
            break
        cand, cand_res = pts[hit], resid[hit]
        k = int(min(8, max(1, len(cand) // 50)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        cv2.setRNGSeed(1)
        _, lbl, cc = cv2.kmeans(cand, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        lbl = lbl.ravel()
        need = max(20, min_count)
        ranked = []
        for c in range(k):
            members = lbl == c
            if members.sum() >= need:
                ranked.append((float(np.median(cand_res[members])), c))   # distinctness
        added = False
        for _, c in sorted(ranked, reverse=True):
            # Most distinct half of the cluster = the stroke core, not its blends.
            members = lbl == c
            colour = cand[members & (cand_res >= np.median(cand_res[members]))].mean(0)
            if (np.linalg.norm(pts - colour, axis=1) <= _MISSING_CORE_DELTA_E).sum() >= need:
                centers = np.vstack([centers, colour[None].astype(np.float32)])
                added = True
                break
        if not added:
            break
    return centers


def _recover_patches(lab: np.ndarray, rgb: np.ndarray, flat: np.ndarray, centers: np.ndarray,
                     max_colors: int, upscale: float) -> np.ndarray:
    """
    Add palette entries for small SOLID patches of a distinct colour (the
    whites and blue irises of a cartoon's eyes). They are flat, so
    _recover_missing (thin features) skips them, and the clustering drops
    them as below _MIN_CLUSTER_SHARE of the image. A patch qualifies when its
    flat pixels are far from every palette colour and two-colour blend
    (_PATCH_DELTA_E), uniform, and form a compact blob of at least
    _PATCH_MIN_SOURCE_PX source pixels — not JPEG noise scattered around.
    """
    if len(centers) >= max_colors:
        return centers
    ys, xs = np.nonzero(flat)
    if len(ys) == 0:
        return centers
    min_px = int(_PATCH_MIN_SOURCE_PX * upscale * upscale)
    pts = np.ascontiguousarray(lab[ys, xs], np.float32)
    pts_rgb = np.ascontiguousarray(rgb[ys, xs], np.float32)
    for _ in range(4):
        if len(centers) >= max_colors:
            break
        resid = np.zeros(flat.shape, np.float32)
        resid[ys, xs] = _mix_residual(pts, pts_rgb, centers)
        hit = (resid > _PATCH_DELTA_E).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
        best = None
        for c in range(1, n):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            col = lab[comp == c]
            colour = np.median(col, axis=0)
            if np.mean(np.linalg.norm(col - colour, axis=1) <= _MISSING_CORE_DELTA_E) < 0.8:
                continue                                   # not one uniform colour
            if _on_colour_line(colour, centers, _PATCH_BLEND_DIST):
                continue                                   # a blend (red fading into black), not an ink
            if best is None or area > best[0]:
                best = (area, colour)
        if best is None:
            break
        centers = np.vstack([centers, best[1][None].astype(np.float32)])
    return centers


def _on_colour_line(colour: np.ndarray, centers: np.ndarray, max_dist: float) -> bool:
    """True if `colour` lies on the CIELAB segment between two palette colours (a blend of them)."""
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist, tt = _segment_distance(colour, centers[i], centers[j])
            if 0.05 < tt < 0.95 and dist <= max_dist:
                return True
    return False


def _find_transitions(labels: np.ndarray, centers: np.ndarray, upscale: float = 1.0,
                      flat: np.ndarray | None = None) -> list[int]:
    """
    Palette entries that are thin bands (no solid body) AND either
      - lie on the colour line between two neighbouring entries (anti-alias /
        halo band), or
      - match the lightness of a LARGER neighbouring entry and differ mostly
        in hue (JPEG chroma bleed / ringing).
    Real thin features — hairlines, outlines — contrast strongly with their
    surroundings and are kept.
    """
    k3 = np.ones((3, 3), np.uint8)
    # "Thin" in SOURCE pixels: an anti-aliased band of a 1-px line is ~upscale
    # working pixels wide (Dumbo at 3.9x: 4-6 px), so a fixed 2 erosions miss it.
    erode_iter = max(_THIN_ERODE_ITER, int(round(_THIN_ERODE_ITER * upscale / 2.0)))
    thin = []
    for k in range(len(centers)):
        mask = (labels == k).astype(np.uint8)
        n = int(mask.sum())
        if n and cv2.erode(mask, k3, iterations=erode_iter).sum() < _THIN_CORE_FRAC * n:
            thin.append(k)
    # A colour with a solid body (a small eye white) is never a "shadow" of a
    # larger neighbour; it can still be a blend band between two neighbours
    # (red fading into black), which the colour-line test below catches.
    solid = set()
    if flat is not None:
        for k in thin:
            mask = labels == k
            if np.count_nonzero(flat & mask) >= _TRANSITION_MAX_FLAT * max(1, int(mask.sum())):
                solid.add(k)
    areas = np.bincount(labels[labels >= 0].astype(np.int64), minlength=len(centers))
    weight = np.array([1.0, _SHADOW_CHROMA_WEIGHT, _SHADOW_CHROMA_WEIGHT], np.float32)
    out = []
    for k in thin:
        mask = (labels == k).astype(np.uint8)
        ring = cv2.dilate(mask, k3, iterations=2).astype(bool) & ~mask.astype(bool)
        neigh = labels[ring]
        neigh = neigh[(neigh >= 0) & (neigh != k)]
        if len(neigh) == 0:
            continue
        counts = np.bincount(neigh, minlength=len(centers)).astype(np.float64)
        share = counts / counts.sum()
        shadow_of = [j for j in range(len(centers))
                     if k not in solid and share[j] >= _NEIGHBOUR_MIN_SHARE and areas[j] > areas[k]
                     and np.linalg.norm((centers[k] - centers[j]) * weight) < _SHADOW_DELTA_E]
        if shadow_of:
            out.append(k)
            continue
        cands = [j for j in np.argsort(-share)[:3] if share[j] >= _NEIGHBOUR_MIN_SHARE]
        for ai in range(len(cands)):
            for bi in range(ai + 1, len(cands)):
                a, b = centers[cands[ai]], centers[cands[bi]]
                dist, t = _segment_distance(centers[k], a, b)
                limit = max(_BETWEEN_MIN_DIST, _BETWEEN_MAX_DIST * float(np.linalg.norm(b - a)))
                if k in solid:
                    # A solid colour is a blend band only if it lies ON the colour
                    # line (red fading into black: 5.9 dE off it), not merely near
                    # it (a light-blue iris between white and black: 16-18 dE off).
                    limit = _BETWEEN_MIN_DIST
                if 0.05 < t < 0.95 and dist <= limit:
                    out.append(k)
                    break
            else:
                continue
            break
    return out


# ── public API ────────────────────────────────────────────────────────────────

def extract_palette(rgb: np.ndarray, opaque: np.ndarray | None = None,
                    max_colors: int = MAX_COLORS, upscale: float = 1.0) -> Palette:
    """
    rgb: (H, W, 3) uint8 sRGB.  opaque: (H, W) bool, False = transparent pixel.
    upscale: working-size / source-size factor (anti-alias bands widen with it).
    """
    h, w = rgb.shape[:2]
    if opaque is None:
        opaque = np.ones((h, w), bool)
    if not opaque.any():
        raise ValueError("Image is fully transparent — nothing to vectorize.")

    lab = rgb_to_lab(rgb)
    flat = _flat_mask(lab, opaque)
    n_opaque = int(opaque.sum())
    flat_share = float(flat.sum()) / n_opaque
    source = flat if flat.sum() >= max(500, 0.01 * n_opaque) else opaque
    samples = lab[source]
    if len(samples) > _MAX_SAMPLES:
        rng = np.random.default_rng(0)
        samples = samples[rng.choice(len(samples), _MAX_SAMPLES, replace=False)]
    samples = np.ascontiguousarray(samples, dtype=np.float32)

    # 1. over-cluster, 2. merge near-duplicates, drop dust, re-centre
    k0 = int(min(_KMEANS_K, max(2, len(np.unique(samples[:20000].round(0), axis=0)))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, lbl, centers = cv2.kmeans(samples, k0, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    weights = np.bincount(lbl.ravel(), minlength=k0).astype(np.float64)
    centers, weights = _merge_close(centers, weights, MERGE_DELTA_E)

    for _ in range(3):
        keep = weights >= _MIN_CLUSTER_SHARE * len(samples)
        if keep.any():
            centers, weights = centers[keep], weights[keep]
        if len(centers) > max_colors:
            top = np.argsort(-weights)[:max_colors]
            centers, weights = centers[top], weights[top]
        centers, weights = _lloyd(samples, centers)
        merged, weights2 = _merge_close(centers, weights, MERGE_DELTA_E)
        if len(merged) == len(centers):
            break
        centers, weights = merged, weights2

    _, sample_dist = _nearest(samples, centers)
    fit = float(np.mean(sample_dist <= _FIT_DELTA_E))
    n_flat_colors = len(centers)
    centers = _recover_missing(lab, rgb, opaque, flat, centers, max_colors)
    n_before_patches = len(centers)
    centers = _recover_patches(lab, rgb, flat, centers, max_colors, upscale)
    # Solid patches were added for being compact uniform blobs: never a band.
    protected = set(range(n_before_patches, len(centers)))

    # 3. label every opaque pixel; 4. dissolve transition bands (palette decisions
    #    are made on the labels WITHOUT the droplet clean-up, see _label)
    labels = _label(lab, rgb, opaque, centers, upscale, dissolve=False, protected=protected)
    dissolved = 0
    for _ in range(3):
        trans = [k for k in _find_transitions(labels, centers, upscale, flat) if k not in protected]
        if not trans or len(centers) - len(trans) < 1:
            break
        keep = np.setdiff1d(np.arange(len(centers)), trans)
        protected = {int(np.flatnonzero(keep == k)[0]) for k in protected if k in keep}
        centers = centers[keep]
        labels = _label(lab, rgb, opaque, centers, upscale, dissolve=False, protected=protected)
        dissolved += len(trans)
    labels = _label(lab, rgb, opaque, centers, upscale, protected=protected)    # final labels, droplets dissolved

    # Re-centre each colour on its flat pixels (true ink colour, not the halo).
    for k in range(len(centers)):
        sel = (labels == k) & flat
        if sel.sum() >= 20:
            centers[k] = lab[sel].mean(0)

    areas = np.bincount(labels[opaque].astype(np.int64), minlength=len(centers))
    order = np.argsort(-areas, kind="stable")
    remap = np.empty(len(order), np.int16)
    remap[order] = np.arange(len(order), dtype=np.int16)
    labels[opaque] = remap[labels[opaque]]
    centers, areas = centers[order], areas[order]
    nonempty = areas > 0
    if not nonempty.all():  # drop empty entries, keep indices dense
        dense = np.cumsum(nonempty) - 1
        labels[opaque] = dense[labels[opaque]].astype(np.int16)
        centers, areas = centers[nonempty], areas[nonempty]

    for pure in (np.array([100.0, 0.0, 0.0], np.float32), np.array([0.0, 0.0, 0.0], np.float32)):
        near = np.linalg.norm(centers - pure, axis=1) <= _PURE_SNAP_DELTA_E
        centers[near] = pure

    is_flat = fit >= _MIN_FIT and flat_share >= _MIN_FLAT_SHARE and len(centers) <= max_colors
    stats = {}
    gradients: dict = {}
    if flat_share >= _MIN_FLAT_SHARE and len(centers) <= max_colors:
        # Flat shapes with a smooth linear shading: flat art once each shaded
        # region gets a gradient fill (pipeline.gradients).
        gradients, gfit = _fit_gradients(rgb, lab, flat, labels, centers)
        if gradients:
            stats["gradient_fit"] = gfit
            # Two shaded regions sharing an edge are one ramp that the colour
            # clustering cut into bands (a full-canvas gradient): not flat art.
            is_flat = is_flat or (gfit >= _MIN_FIT and not _gradients_touch(labels, set(gradients)))
        if not is_flat:
            gradients = {}
    if not is_flat and flat_share >= _MIN_FLAT_SHARE:
        # Smooth shadings cut into bands by the clustering: merge each ramp's
        # bands back into one region with a linear / radial gradient
        # (pipeline.gradient_regions). Flat art if the image is then explained.
        res = _gradient_regions(rgb, lab, flat, opaque, labels, centers, upscale)
        if res is not None:
            labels, centers, areas, gradients, rstats = res
            stats.update(rstats)
            is_flat = True
    return Palette(
        colors_rgb=lab_to_rgb(centers.reshape(-1, 1, 3)).reshape(-1, 3),
        colors_lab=centers,
        labels=labels,
        areas=areas,
        is_flat_art=bool(is_flat),
        stats={"fit": fit, "flat_share": flat_share, "dissolved": dissolved,
               "recovered": len(centers) - n_flat_colors + dissolved, **stats},
        gradients=gradients,
    )


_REGION_IMAGE_FIT = 0.75  # share of flat pixels the gradient-region model must explain ...
_REGION_MIN_SHARE = 0.25  # ... with at least this share of them in gradient regions. The rest
                          # stays banded, as the Inkscape engine would posterize it anyway (a
                          # chrome trophy); a photo's textures neither merge nor fit.


def _gradient_regions(rgb: np.ndarray, lab: np.ndarray, flat: np.ndarray, opaque: np.ndarray,
                      labels: np.ndarray, centers: np.ndarray, upscale: float):
    """
    Merge banded shadings into gradient regions; accept the result when it
    explains the image: flat pixels of a gradient region within
    REGION_FIT_DE of its gradient, every other flat pixel within
    _FIT_DELTA_E of its flat colour (the flat-art standard), for at least
    _REGION_IMAGE_FIT of them, with gradient regions covering at least
    _REGION_MIN_SHARE. Returns
    (labels, centers, areas, gradients, stats) sorted largest first, or None.
    """
    from pipeline.gradient_regions import REGION_FIT_DE, merge_gradient_regions

    res = merge_gradient_regions(rgb, lab, flat, labels, centers, upscale)
    if res is None:
        return None
    labels, centers, gradients, stats = res
    ys, xs = np.nonzero(flat & (labels >= 0))
    if len(ys) > 300_000:
        sel = np.random.default_rng(0).choice(len(ys), 300_000, replace=False)
        ys, xs = ys[sel], xs[sel]
    lk = labels[ys, xs]
    model = centers[lk].astype(np.float64)
    tol = np.full(len(ys), _FIT_DELTA_E)
    for k, g in gradients.items():
        sel = lk == k
        if sel.any():
            model[sel] = _rgb_f_to_lab(g.evaluate(xs[sel], ys[sel]))
            tol[sel] = REGION_FIT_DE
    fit = float(np.mean(np.linalg.norm(lab[ys, xs] - model, axis=1) <= tol))
    share = float(np.mean(tol > _FIT_DELTA_E))
    stats.update(region_fit=round(fit, 4), region_share=round(share, 4))
    if fit < _REGION_IMAGE_FIT or share < _REGION_MIN_SHARE:
        return None
    # Largest first (paint order); drop colours that lost all their pixels to regions.
    areas = np.bincount(labels[opaque].astype(np.int64), minlength=len(centers))
    order = [int(k) for k in np.argsort(-areas, kind="stable") if areas[k] > 0]
    remap = np.full(len(centers), -1, np.int16)
    remap[order] = np.arange(len(order), dtype=np.int16)
    labels = labels.copy()
    labels[opaque] = remap[labels[opaque]]
    gradients = {int(remap[k]): g for k, g in gradients.items()}
    return labels, centers[order], areas[order], gradients, stats


_GRADIENT_TOUCH_PX = 20   # shared edge (px) that makes two shaded regions one cut ramp


def _gradients_touch(labels: np.ndarray, keys: set) -> bool:
    """True if two different gradient-filled colours share an edge of >= _GRADIENT_TOUCH_PX."""
    if len(keys) < 2:
        return False
    sel = np.array(sorted(keys))
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        m = (a != b) & np.isin(a, sel) & np.isin(b, sel)
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]).astype(np.int64), np.maximum(a[m], b[m]).astype(np.int64)
        if np.bincount(lo * 1024 + hi).max() >= _GRADIENT_TOUCH_PX:
            return True
    return False


def _fit_gradients(rgb: np.ndarray, lab: np.ndarray, flat: np.ndarray, labels: np.ndarray,
                   centers: np.ndarray) -> tuple[dict, float]:
    """
    Gradient fill per shaded colour region, and the image fit with them: the
    area-weighted share of core pixels explained by their region's model
    (gradient where one was accepted, flat colour elsewhere).
    """
    from pipeline.gradients import fit_gradient

    gradients, num, den = {}, 0.0, 0.0
    for k in range(len(centers)):
        region = labels == k
        if not region.any():
            continue
        g, fit_g, fit_f = fit_gradient(rgb, lab, region, flat, centers[k])
        if g is None and fit_f == 0.0:
            continue                       # too small to judge
        area = float(region.sum())
        num += area * (fit_g if g is not None else fit_f)
        den += area
        if g is not None:
            gradients[k] = g
    return gradients, (num / den if den else 0.0)


def assign_labels(rgb: np.ndarray, opaque: np.ndarray, colors_lab: np.ndarray,
                  upscale: float) -> np.ndarray:
    """
    Label an image (e.g. a high-resolution crop) with an EXISTING palette —
    same blend model and fringe clean-up as extract_palette, no palette changes.
    """
    lab = rgb_to_lab(rgb)
    return _label(lab, rgb, opaque, np.asarray(colors_lab, np.float32), upscale)


def unify_text_colours(labels: np.ndarray, colors_lab: np.ndarray, boxes,
                       offset: tuple[float, float] = (0.0, 0.0),
                       scale: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """
    One ink per word. Inside each detected word box, text pixels whose colours
    belong to one similarity group (e.g. black and dark olive) all take the
    group colour that covers most of the word, so a word is never printed half
    black, half olive. The box's background colour (the colour along its
    border) is excluded, so dark text on an olive background never merges into
    it. Boxes are (x, y, w, h); `offset`/`scale` map them into this label map
    (label px = (box px - offset) / scale) for high-resolution crops.

    Only the word's own pixels are recoloured, and only colours close to the
    INK ITSELF (within _UNIFY_DELTA_E) count as that ink: similarity groups are
    transitive, and a gradient highlight is a chain of small steps that links
    the background red to the white of the letters through its bands.

    A colour that covers more than _UNIFY_GRAPHIC_SHARE of the image outside
    every word box is a graphic's colour and is never repainted.

    A patch of such a colour is part of the word when it lies inside the box,
    touches the background (a letter, or part of one, printed in the other
    shade) and borders almost only background and ink. It is not when it
    continues outside the box (a graphic the word overlaps, e.g. a figure
    behind the lettering), is enclosed by the ink (a letter's counter that
    shows that graphic through it) or borders other colours (a band of a
    highlight or a shading): those keep their colour.
    """
    centers = np.asarray(colors_lab, np.float32)
    groups = _similar_groups(centers, _UNIFY_DELTA_E)
    if not groups or not boxes:
        return labels
    out = labels.copy()
    h, w = out.shape
    ox, oy = offset
    sx, sy = scale
    # Graphic colours: a colour covering a large area OUTSIDE every word box is
    # a picture's colour (the light-green player), and its patches inside a
    # word are that picture showing through a letter (an open 's' counter),
    # never a letter printed in another shade (JPEG olive appears only in text).
    in_box = np.zeros((h, w), bool)
    for bx, by, bw, bh in boxes:
        x0, y0 = max(0, int(np.floor((bx - ox) / sx))), max(0, int(np.floor((by - oy) / sy)))
        x1, y1 = min(w, int(np.ceil((bx + bw - ox) / sx))), min(h, int(np.ceil((by + bh - oy) / sy)))
        in_box[y0:y1, x0:x1] = True
    outside = out[~in_box]
    outside_area = np.bincount(outside[outside >= 0].astype(np.int64), minlength=len(centers))
    graphic = outside_area >= _UNIFY_GRAPHIC_SHARE * out.size
    for bx, by, bw, bh in boxes:
        x0, y0 = int(np.floor((bx - ox) / sx)), int(np.floor((by - oy) / sy))
        x1, y1 = int(np.ceil((bx + bw - ox) / sx)), int(np.ceil((by + bh - oy) / sy))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        sub = out[y0:y1, x0:x1]
        border = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]])
        border = border[border >= 0]
        bg = int(np.bincount(border).argmax()) if len(border) else -1
        # OCR boxes may clip glyph edges by a few pixels.
        m = max(3, (y1 - y0) // 10)
        for group in groups:
            cand = [k for k in group if k != bg]
            if len(cand) < 2:
                continue
            counts = [int(np.count_nonzero(sub == k)) for k in cand]
            if not any(counts):
                continue
            ink = cand[int(np.argmax(counts))]
            same_ink = {k for k in cand if np.linalg.norm(centers[k] - centers[ink]) < _UNIFY_DELTA_E}
            word_colours = np.array(sorted(same_ink | {bg}))
            for k, cnt in zip(cand, counts):
                if k == ink or cnt == 0 or k not in same_ink or graphic[k]:
                    continue
                _, comp, stats, _ = cv2.connectedComponentsWithStats((out == k).astype(np.uint8), connectivity=8)
                comp_sub = comp[y0:y1, x0:x1]
                for c in np.unique(comp_sub[sub == k]):
                    cx, cy, cw, ch = (int(v) for v in stats[c, :4])
                    if not (cx >= x0 - m and cy >= y0 - m and cx + cw <= x1 + m and cy + ch <= y1 + m):
                        continue                       # continues outside the word: a graphic
                    wx0, wy0 = max(0, cx - 1), max(0, cy - 1)
                    win = comp[wy0:cy + ch + 1, wx0:cx + cw + 1] == c
                    ring = cv2.dilate(win.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~win
                    around = out[wy0:cy + ch + 1, wx0:cx + cw + 1][ring]
                    if (len(around)
                            and np.count_nonzero(around == bg) >= _UNIFY_MIN_BG_TOUCH * len(around)
                            and np.count_nonzero(np.isin(around, word_colours))
                            >= _UNIFY_MIN_LETTER_BORDER * len(around)):
                        sub[comp_sub == c] = ink
                    # else: enclosed by the ink (a counter showing what is behind the
                    # word) or bordered by other colours (a highlight band)
    return out


# ── label smoothing (stair-step / jaggy edge removal) ─────────────────────────

def smooth_labels(labels: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian "vote" filter on the label map: every pixel takes the label with
    the highest blurred share in its neighbourhood. Low-resolution sources
    upscaled to working size carry staircase edges (one source pixel = several
    working pixels); this rounds the steps off before tracing so the tracer
    fits a smooth curve instead of following the stairs. Features wider than
    ~2*sigma are preserved. Transparent pixels (-1) take part as their own
    class, so alpha edges are smoothed too.
    """
    if sigma <= 0:
        return labels
    ids = np.unique(labels)
    if len(ids) < 2:
        return labels
    best = np.full(labels.shape, -1.0, np.float32)
    out = labels.copy()
    for k in ids:
        score = cv2.GaussianBlur((labels == k).astype(np.float32), (0, 0), sigma)
        better = score > best
        out[better] = k
        best[better] = score[better]
    return out


def despeckle(labels: np.ndarray, min_px: int, protect: np.ndarray | None = None) -> np.ndarray:
    """
    Absorb connected components smaller than min_px into the surrounding
    colour (the label with the highest Gaussian-weighted share around them).
    Removes leftover halo specks and JPEG dust before tracing. Components that
    touch `protect` (e.g. detected text boxes) only need _MIN_PROTECTED_PX, so
    full stops and the counters of small letters survive.
    """
    if min_px <= 1:
        return labels
    small = np.zeros(labels.shape, bool)
    for k in np.unique(labels):
        n, comp, stats, _ = cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA]
        tiny = area < min_px
        if protect is not None:
            touches = np.bincount(comp[protect], minlength=n) > 0
            tiny &= ~(touches & (area >= _MIN_PROTECTED_PX))
        tiny[0] = False
        if tiny.any():
            small |= tiny[comp]
    if not small.any():
        return labels
    sigma = max(2.0, float(np.sqrt(min_px)))
    best = np.full(labels.shape, -1.0, np.float32)
    out = labels.copy()
    keep = ~small
    for k in np.unique(labels[keep]):
        score = cv2.GaussianBlur(((labels == k) & keep).astype(np.float32), (0, 0), sigma)
        better = small & (score > best)
        out[better] = k
        best[better] = score[better]
    return out


_MIN_PROTECTED_PX = 3


def restore_lost(before: np.ndarray, after: np.ndarray, min_px: int = 3) -> np.ndarray:
    """
    Topology guard: every connected component of `before` (>= min_px) that has
    NO pixel of its colour left in `after` is put back. Smoothing may round a
    feature but must never erase it — the hole of an 'e', a full stop, a thin
    gap between letters.
    """
    out = after.copy()
    for k in np.unique(before):
        mask = (before == k).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            continue
        survived = np.bincount(comp[(after == k) & (mask > 0)], minlength=n)
        lost = (survived == 0) & (stats[:, cv2.CC_STAT_AREA] >= min_px)
        lost[0] = False
        if lost.any():
            out[lost[comp]] = k
    return out


def refine_labels(labels: np.ndarray, upscale: float, protect: np.ndarray | None = None) -> np.ndarray:
    """Despeckle, smooth staircase edges, and restore any feature the smoothing erased."""
    clean = despeckle(labels, speck_size(upscale), protect)
    return restore_lost(clean, smooth_labels(clean, edge_sigma(upscale)), _MIN_PROTECTED_PX)


def speck_size(upscale: float) -> int:
    """Smallest component (working px) kept: ~1.2x1.2 source pixels."""
    return int(max(4, round(1.5 * upscale * upscale)))


def edge_sigma(upscale: float) -> float:
    """Smoothing radius (working px) for a source upscaled by `upscale`."""
    return float(np.clip(0.5 * upscale, 0.8, 2.0))


# ── file helper used by the pipeline ──────────────────────────────────────────

def analyze_image(path: str, upscale: float = 1.0) -> Palette:
    """
    Load an image (alpha >= ALPHA_THRESHOLD = opaque), extract its palette and
    smooth the label map for the given working-size upscale factor.
    """
    from PIL import Image
    from pipeline.imaging import ALPHA_THRESHOLD, has_transparency

    with Image.open(path) as img:
        transparent = has_transparency(img)
        rgba = np.asarray(img.convert("RGBA"))
    opaque = rgba[:, :, 3] >= ALPHA_THRESHOLD if transparent else np.ones(rgba.shape[:2], bool)
    pal = extract_palette(np.ascontiguousarray(rgba[:, :, :3]), opaque, upscale=upscale)
    pal.labels = refine_labels(pal.labels, upscale)
    opaque = pal.labels >= 0
    pal.areas = np.bincount(pal.labels[opaque].astype(np.int64), minlength=len(pal.colors_rgb))
    if (pal.areas == 0).any():  # a colour smoothed/absorbed away entirely: drop it
        keep = pal.areas > 0
        dense = (np.cumsum(keep) - 1).astype(np.int16)
        pal.labels[opaque] = dense[pal.labels[opaque]]
        pal.colors_rgb, pal.colors_lab, pal.areas = pal.colors_rgb[keep], pal.colors_lab[keep], pal.areas[keep]
    pal.stats["transparent"] = transparent
    return pal


def write_snapped(pal: Palette, out_png: str, *, flatten_on_white: bool = False) -> None:
    """
    Write the palette-snapped image. Transparent pixels stay transparent
    (alpha 0) unless flatten_on_white is set (for tracers without alpha support).
    """
    from PIL import Image

    rgb = pal.snapped_rgb()
    if pal.stats.get("transparent") and not flatten_on_white:
        alpha = np.where(pal.labels >= 0, 255, 0).astype(np.uint8)
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(out_png)
    else:
        Image.fromarray(rgb, "RGB").save(out_png)
