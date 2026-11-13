"""Exact primitive fitting: polygons with sharp corners, circles, ellipses."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import re
import unittest

import numpy as np

from helpers import binary_shape
from pipeline.shapes import extract_primitives

E_POLY = [(30, 20), (120, 20), (120, 40), (55, 40), (55, 70), (105, 70), (105, 90), (55, 90),
          (55, 120), (125, 120), (125, 140), (30, 140)]


def _fit(draw_fn):
    mask = binary_shape(draw_fn)
    prims, rest = extract_primitives(mask)
    return prims, rest


def _numbers(d):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", d)]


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

    def test_rounded_rectangle_stays_a_curve(self):
        prims, rest = _fit(lambda d, s: d.rounded_rectangle([20 * s, 30 * s, 140 * s, 130 * s], radius=18 * s, fill=255))
        self.assertEqual(prims, [])
        self.assertGreater(int(rest.sum()), 0)

    def test_organic_blob_stays_a_curve(self):
        prims, _ = _fit(lambda d, s: (d.ellipse([20 * s, 10 * s, 120 * s, 80 * s], fill=255),
                                      d.ellipse([40 * s, 70 * s, 140 * s, 150 * s], fill=255)))
        self.assertEqual(prims, [])


if __name__ == "__main__":
    unittest.main()
