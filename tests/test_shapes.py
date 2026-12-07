"""Exact primitive fitting: polygons with sharp corners, circles, ellipses."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import re
import unittest

import numpy as np

from helpers import binary_shape
from pipeline.geometry_metrics import flatten_path
from pipeline.shapes import extract_primitives

E_POLY = [(30, 20), (120, 20), (120, 40), (55, 40), (55, 70), (105, 70), (105, 90), (55, 90),
          (55, 120), (125, 120), (125, 140), (30, 140)]


def _fit(draw_fn):
    mask = binary_shape(draw_fn)
    prims, rest = extract_primitives(mask)
    return prims, rest


def _numbers(d):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", d)]


def _serrated(mask, seed=3):
    """
    Move the left and right edge of rows by -1 / +1 px (15 % each): serrated
    edges with ~0.6 px rms, i.e. ~0.3 source px at 2 px per source pixel —
    what a poorly anti-aliased JPEG logo measured.
    """
    rng = np.random.default_rng(seed)
    out = mask.copy()
    for y in range(mask.shape[0]):
        xs = np.flatnonzero(mask[y])
        if len(xs) < 4:
            continue
        x0, x1 = (xs[0] + int(rng.choice([-1, 0, 1], p=[0.15, 0.7, 0.15])),
                  xs[-1] + int(rng.choice([-1, 0, 1], p=[0.15, 0.7, 0.15])))
        out[y] = False
        out[y, x0:x1 + 1] = True
    return out


class ShapeTests(unittest.TestCase):
    def assertPolygon(self, draw_fn, expected_vertices, tol=0.35):
        prims, rest = _fit(draw_fn)
        self.assertEqual(len(prims), 1)
        self.assertEqual(prims[0].kind, "polygon")
        self.assertEqual(int(rest.sum()), 0)
        pts = np.array(_numbers(prims[0].d)).reshape(-1, 2)
        for v in expected_vertices:
            self.assertLess(np.min(np.linalg.norm(pts - np.array(v), axis=1)), tol, f"vertex {v} missing")

    def test_axis_aligned_square_is_exact(self):
        self.assertPolygon(lambda d, s: d.rectangle([30 * s, 40 * s, 110 * s, 120 * s], fill=255),
                           [(30, 40), (110, 40), (110, 120), (30, 120)], tol=0.01)

    def test_letter_e_polygon_has_exact_corners(self):
        self.assertPolygon(lambda d, s: d.polygon([(x * s, y * s) for x, y in E_POLY], fill=255), E_POLY, tol=0.01)

    def test_triangle_tips_are_rebuilt(self):
        self.assertPolygon(lambda d, s: d.polygon([(80 * s, 10 * s), (150 * s, 140 * s), (10 * s, 140 * s)], fill=255),
                           [(80, 10), (150, 140), (10, 140)], tol=0.4)

    def test_rotated_rectangle(self):
        corners = [(40, 20), (140, 60), (120, 110), (20, 70)]
        self.assertPolygon(lambda d, s: d.polygon([(x * s, y * s) for x, y in corners], fill=255), corners, tol=0.4)

    def test_circle(self):
        prims, _ = _fit(lambda d, s: d.ellipse([20 * s, 25 * s, 130 * s, 135 * s], fill=255))
        self.assertEqual(prims[0].kind, "circle")
        r = _numbers(prims[0].d)[2]
        self.assertAlmostEqual(r, 55.0, delta=0.3)

    def test_ring_is_two_circles(self):
        prims, _ = _fit(lambda d, s: (d.ellipse([20 * s, 20 * s, 140 * s, 140 * s], fill=255),
                                      d.ellipse([45 * s, 45 * s, 115 * s, 115 * s], fill=0)))
        self.assertEqual(prims[0].kind, "circle")
        self.assertEqual(prims[0].d.count("M"), 2)

    def test_ellipse(self):
        prims, _ = _fit(lambda d, s: d.ellipse([10 * s, 40 * s, 150 * s, 110 * s], fill=255))
        self.assertEqual(prims[0].kind, "ellipse")

    def test_rounded_rectangle_keeps_round_corners(self):
        """Straight sides become lines; the rounded corners stay curves, never sharp corners."""
        prims, rest = _fit(lambda d, s: d.rounded_rectangle([20 * s, 30 * s, 140 * s, 130 * s], radius=18 * s, fill=255))
        self.assertEqual(len(prims), 1)
        self.assertEqual(prims[0].kind, "outline")
        self.assertEqual(int(rest.sum()), 0)
        self.assertEqual(prims[0].d.count("L"), 4)
        self.assertGreaterEqual(prims[0].d.count("C"), 4)
        pts = np.array(_numbers(prims[0].d)).reshape(-1, 2)
        for corner in [(20, 30), (140, 30), (140, 130), (20, 130)]:
            self.assertGreater(np.min(np.linalg.norm(pts - np.array(corner), axis=1)), 3.0)

    def test_serrated_slanted_stroke_becomes_straight_lines(self):
        """
        A slanted stroke whose edges are serrated by +-1 px (poor anti-aliasing,
        JPEG) is four straight lines with sharp corners, not a wiggly trace.
        """
        corners = [(60, 280), (124, 280), (264, 40), (200, 40)]     # drawn at 2 px per source px
        mask = _serrated(binary_shape(lambda d, s: d.polygon([(x * s, y * s) for x, y in corners], fill=255),
                                      size=(320, 320)))
        prims, rest = extract_primitives(mask, px_scale=2.0)
        self.assertEqual(len(prims), 1)
        self.assertEqual(prims[0].kind, "outline")
        self.assertEqual(int(rest.sum()), 0)
        self.assertEqual(prims[0].d.count("L"), 4)
        self.assertEqual(prims[0].d.count("C"), 0)
        pts = np.array(_numbers(prims[0].d)).reshape(-1, 2)
        for v in corners:
            self.assertLess(np.min(np.linalg.norm(pts - np.array(v), axis=1)), 2.0, f"corner {v} missing")

    def test_gently_bowed_stroke_keeps_its_curve(self):
        """
        A long stem with one edge bowed by 0.8 source px (Comic Sans-like) is
        a curve on that side, however long — not two snapped lines with a jog
        between them (each half alone passes the bow test). The binary mask
        itself is up to ~0.5 px off the true edge (Potrace: 0.29 px).
        """
        def draw(d, s):
            right = [(180 + 1.6 * (1 - ((y - 160) / 120) ** 2), y) for y in np.linspace(40, 280, 61)]
            d.polygon([(x * s, y * s) for x, y in [(80, 280), (80, 40)] + right], fill=255)
        mask = binary_shape(draw, size=(240, 320))                  # drawn at 2 px per source px
        prims, rest = extract_primitives(mask, px_scale=2.0)
        self.assertEqual(len(prims), 1)
        self.assertEqual(prims[0].kind, "outline")
        self.assertGreaterEqual(prims[0].d.count("C"), 1)
        poly = np.vstack(flatten_path(prims[0].d))
        right = poly[(poly[:, 0] > 130) & (np.abs(poly[:, 1] - 160) < 40)]
        true_x = 180 + 1.6 * (1 - ((right[:, 1] - 160) / 120) ** 2)
        self.assertLess(float(np.abs(right[:, 0] - true_x).max()), 0.8)    # 0.4 source px
        # no line ends part-way down the bowed side (two snapped lines with a jog)
        line_ends = [(float(x), float(y)) for x, y in re.findall(r"L(-?[\d.]+),(-?[\d.]+)", prims[0].d)]
        self.assertFalse([p for p in line_ends if p[0] > 130 and 50 < p[1] < 270], prims[0].d)

    def test_small_serrated_shape_is_left_to_potrace(self):
        """Below the size gate (small text) noise and shape cannot be separated: Potrace traces it."""
        mask = _serrated(binary_shape(lambda d, s: d.polygon([(20 * s, 60 * s), (30 * s, 60 * s),
                                                              (44 * s, 10 * s), (34 * s, 10 * s)], fill=255)))
        prims, rest = extract_primitives(mask, px_scale=1.0)
        self.assertEqual(prims, [])
        self.assertEqual(int(rest.sum()), int(mask.sum()))

    def test_organic_blob_stays_a_curve(self):
        prims, _ = _fit(lambda d, s: (d.ellipse([20 * s, 10 * s, 120 * s, 80 * s], fill=255),
                                      d.ellipse([40 * s, 70 * s, 140 * s, 150 * s], fill=255)))
        self.assertEqual(prims, [])


if __name__ == "__main__":
    unittest.main()
