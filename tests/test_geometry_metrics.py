"""Wobble: deviation of an outline from its own smoothed copy, corners excluded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unittest

import helpers  # noqa: F401  (puts the project root on sys.path)
from pipeline.geometry_metrics import flatten_path, outline_wobble


def _svg(*ds, transform=None):
    g = f'<g transform="{transform}">' if transform else "<g>"
    return ('<svg xmlns="http://www.w3.org/2000/svg">' + g
            + "".join(f'<path d="{d}"/>' for d in ds) + "</g></svg>")


def _serrated_square(amplitude):
    teeth = " ".join(f"L{x},{10 + (amplitude if (x // 2) % 2 else -amplitude)}" for x in range(12, 110))
    return f"M10,10 {teeth} L110,10 L110,110 L10,110 Z"


class WobbleTests(unittest.TestCase):
    def test_straight_polygon_has_no_wobble(self):
        self.assertEqual(outline_wobble(_svg("M10,10 L110,10 L110,110 L10,110 Z"))["wobble_p95"], 0.0)

    def test_serration_is_measured_and_grows_with_amplitude(self):
        small = outline_wobble(_svg(_serrated_square(0.2)))["wobble_p95"]
        big = outline_wobble(_svg(_serrated_square(0.5)))["wobble_p95"]
        self.assertGreater(small, 0.05)
        self.assertGreater(big, 2 * small)

    def test_source_pixels_scale_the_measure(self):
        """The same wiggle is half as big when every source pixel spans 2 SVG units."""
        a = outline_wobble(_svg(_serrated_square(0.5)), source_px=1.0)["wobble_p95"]
        b = outline_wobble(_svg(_serrated_square(1.0)), source_px=2.0)["wobble_p95"]
        self.assertGreater(b, 0.0)
        self.assertLess(abs(a - b) / a, 0.35)

    def test_smooth_circle_wobbles_far_less_than_serration(self):
        circle = ("M0,50 C0,22 22,0 50,0 C78,0 100,22 100,50 C100,78 78,100 50,100 "
                  "C22,100 0,78 0,50 Z")
        self.assertLess(outline_wobble(_svg(circle))["wobble_p95"],
                        0.25 * outline_wobble(_svg(_serrated_square(0.5)))["wobble_p95"])

    def test_arcs_are_exact_and_skipped(self):
        self.assertEqual(flatten_path("M0,0 A10,10 0 1 0 20,0 A10,10 0 1 0 0,0 Z"), [])

    def test_relative_commands_and_transforms(self):
        polys = flatten_path("m10,10 l100,0 l0,100 l-100,0 z")
        self.assertEqual(len(polys), 1)
        self.assertAlmostEqual(float(polys[0][:, 0].max()), 110.0)
        scaled = outline_wobble(_svg(_serrated_square(0.5), transform="translate(0,200) scale(1,-1)"))
        self.assertGreater(scaled["wobble_p95"], 0.1)


if __name__ == "__main__":
    unittest.main()
