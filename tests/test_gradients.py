"""Linear gradient fills for shaded flat regions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unittest

import numpy as np

import helpers  # noqa: F401  (puts the project root on sys.path)
from pipeline.gradients import fit_gradient, invert_affine, parse_transform
from pipeline.palette import _flat_mask, rgb_to_lab

TOP, BOTTOM = np.array([229, 45, 39]), np.array([192, 25, 30])


def _image(shaded: bool):
    h, w = 200, 300
    rgb = np.full((h, w, 3), 255, np.uint8)
    region = np.zeros((h, w), bool)
    region[30:170, 40:260] = True
    t = ((np.arange(h) - 30) / 140.0).clip(0, 1)[:, None, None]
    col = TOP + t * (BOTTOM - TOP) if shaded else np.broadcast_to(TOP, (h, 1, 3))
    rgb[region] = np.broadcast_to(col, (h, w, 3))[region].round().astype(np.uint8)
    lab = rgb_to_lab(rgb)
    flat = _flat_mask(lab, np.ones((h, w), bool))
    return rgb, lab, region, flat, lab[region].mean(0)


class GradientFitTests(unittest.TestCase):
    def test_vertical_shading_becomes_a_vertical_gradient(self):
        g, fit_g, fit_f = fit_gradient(*_image(True))
        self.assertIsNotNone(g)
        self.assertGreater(fit_g, 0.95)
        self.assertLess(fit_f, 0.9)
        self.assertLess(abs(g.x2 - g.x1), 2.0)                       # direction: vertical
        top, bottom = (g.stops[0][1], g.stops[-1][1]) if g.y1 < g.y2 else (g.stops[-1][1], g.stops[0][1])
        self.assertLess(np.abs(np.array(top) - TOP).max(), 6)
        self.assertLess(np.abs(np.array(bottom) - BOTTOM).max(), 6)
        self.assertLess(min(g.y1, g.y2), 45)
        self.assertGreater(max(g.y1, g.y2), 155)

    def test_flat_region_keeps_a_flat_colour(self):
        g, _, fit_f = fit_gradient(*_image(False))
        self.assertIsNone(g)
        self.assertGreater(fit_f, 0.99)

    def test_two_alternating_inks_are_not_a_gradient(self):
        """Bands of black and dark navy in one colour class: a back-and-forth profile, not a shading."""
        rgb, lab, region, flat, _ = _image(False)
        for y0 in range(30, 170, 35):
            rgb[y0:y0 + 18, 40:260] = (0, 0, 0)
            rgb[y0 + 18:y0 + 35, 40:260] = (15, 18, 26)
        lab = rgb_to_lab(rgb)
        flat = _flat_mask(lab, np.ones(region.shape, bool))
        g, _, _ = fit_gradient(rgb, lab, region, flat, lab[region].mean(0))
        self.assertIsNone(g)

    def test_shaded_icon_is_flat_art_with_one_gradient(self):
        """An app icon: red shape fading top to bottom with a white triangle -> flat art + 1 gradient fill."""
        from pipeline.palette import extract_palette
        rgb, *_ = _image(True)
        yy, xx = np.mgrid[:200, :300]
        rgb[(xx >= 120) & (xx <= 190) & (np.abs(yy - 100) <= (xx - 120) * 0.6)] = 255   # play triangle
        pal = extract_palette(rgb)
        self.assertTrue(pal.is_flat_art)
        self.assertEqual(len(pal.gradients), 1)

    def test_corner_glow_becomes_a_radial_gradient(self):
        """A square lit from just outside its bottom-left corner (Instagram-style glow) -> radial."""
        h, w = 220, 220
        yy, xx = np.mgrid[:h, :w]
        t = (np.hypot(xx - 20.0, yy - 210.0) / 260.0).clip(0, 1)[..., None]
        inner, outer = np.array([254, 213, 118]), np.array([76, 99, 210])
        rgb = np.full((h, w, 3), 255, np.uint8)
        region = np.zeros((h, w), bool)
        region[30:200, 30:200] = True
        rgb[region] = (inner + t * (outer - inner))[region].round().astype(np.uint8)
        lab = rgb_to_lab(rgb)
        flat = _flat_mask(lab, np.ones((h, w), bool))
        g, fit_g, _ = fit_gradient(rgb, lab, region, flat, lab[region].mean(0))
        self.assertIsNotNone(g)
        self.assertEqual(g.kind, "radial")
        self.assertGreater(fit_g, 0.95)
        self.assertLess(np.hypot(g.cx - 20, g.cy - 210), 25)
        ys, xs = np.nonzero(region)
        err = np.abs(g.evaluate(xs, ys) - rgb[ys, xs]).max(1)
        self.assertLess(np.percentile(err, 95), 8)

    def test_critic_reads_gradient_pixels_by_their_region(self):
        """A rendered gradient pixel matches its region, not the nearest palette colour."""
        from pipeline.gradients import Gradient
        from pipeline.quality import _match_gradient_targets
        g = Gradient(0, 0, 0, 99, [(0.0, (230, 40, 40)), (1.0, (120, 20, 160))])
        colors_lab = rgb_to_lab(np.array([[[175, 30, 100]], [[120, 20, 160]]], np.uint8)).reshape(-1, 3)
        target = np.zeros((100, 10), np.int16)                 # all of it is the gradient region 0
        ys, xs = np.mgrid[:100, :10]
        rgba = np.zeros((100, 10, 4), np.uint8)
        rgba[..., :3] = g.evaluate(xs.ravel(), ys.ravel()).reshape(100, 10, 3).round()
        rgba[..., 3] = 255
        nearest = np.where(ys > 70, 1, 0).astype(np.int16)    # the bottom looks like colour 1
        out = _match_gradient_targets(nearest, rgba, target, colors_lab, {0: g})
        self.assertTrue((out == 0).all())

    def test_compose_keeps_close_inks_apart(self):
        """Two bands 15 apart are painted with their own colours when merging is off."""
        import tempfile, re
        from pipeline.compose import compose_svg
        seg = lambda c: {"traced_svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
                                       '<path d="M0,0 L5,0 L5,5 Z"/></svg>', "color": c}
        with tempfile.TemporaryDirectory() as d:
            out = f"{d}/o.svg"
            compose_svg([seg((206, 60, 118)), seg((216, 71, 103))], out, background_rect=False,
                        quiet=True, merge_tolerance=0)
            fills = re.findall(r'fill="(#[0-9a-f]{6})"', Path(out).read_text())
        self.assertEqual(fills, ["#ce3c76", "#d84767"])

    def test_transform_inverse_round_trip(self):
        a = parse_transform("translate(10,1200) scale(0.1,-0.1)")
        self.assertEqual(tuple(round(v, 9) for v in a), (0.1, 0.0, 0.0, -0.1, 10.0, 1200.0))
        i = invert_affine(a)
        x, y = 37.0, 81.0
        u, v = a[0] * x + a[2] * y + a[4], a[1] * x + a[3] * y + a[5]
        self.assertAlmostEqual(i[0] * u + i[2] * v + i[4], x)
        self.assertAlmostEqual(i[1] * u + i[3] * v + i[5], y)


if __name__ == "__main__":
    unittest.main()
