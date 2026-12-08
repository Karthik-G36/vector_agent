"""Palette extraction, edge-pixel assignment and topology-safe refinement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unittest

import cv2
import numpy as np
from PIL import Image

from helpers import GREY, NAVY, WHITE, YELLOW, antialiased, jpeg
from pipeline.palette import (_dissolve_unearned, assign_labels, despeckle, edge_sigma, extract_palette,
                              refine_labels, restore_lost, rgb_to_lab, smooth_labels, speck_size,
                              unify_text_colours)


def _nearest_index(palette, colour):
    lab = rgb_to_lab(palette.colors_rgb.reshape(-1, 1, 3)).reshape(-1, 3)
    ref = rgb_to_lab(np.array([[colour]], np.uint8)).reshape(3)
    return int(np.argmin(np.linalg.norm(lab - ref, axis=1)))


class PaletteTests(unittest.TestCase):
    def test_halo_does_not_borrow_unrelated_colours(self):
        """Edge pixels of navy shapes become navy/white, never the grey or yellow of distant bars."""
        def draw(d, s):
            d.rectangle([0, 0, 400 * s, 6 * s], fill=YELLOW)
            d.rectangle([0, 290 * s, 200 * s, 300 * s], fill=GREY)
            for x in range(20, 360, 70):
                d.polygon([(x * s, 250 * s), ((x + 30) * s, 40 * s), ((x + 60) * s, 250 * s)], outline=NAVY, width=7 * s)
            d.ellipse([150 * s, 100 * s, 260 * s, 210 * s], fill=NAVY)
        img = jpeg(antialiased(draw, (400, 300), WHITE + (255,)), 70).resize((800, 600), Image.LANCZOS)
        pal = extract_palette(np.asarray(img), upscale=2.0)
        self.assertEqual(len(pal.colors_rgb), 4)
        labels = refine_labels(pal.labels, 2.0)
        body = labels[30:560, :]
        self.assertEqual(int(np.isin(body, [_nearest_index(pal, GREY), _nearest_index(pal, YELLOW)]).sum()), 0)
        self.assertTrue(pal.is_flat_art)

    def test_thin_lines_are_kept(self):
        def draw(d, s):
            for y in range(20, 200, 30):
                d.line([(10 * s, y * s), (390 * s, (y + 15) * s)], fill=(0, 0, 0), width=2 * s)
        img = antialiased(draw, (400, 220), (255, 255, 255, 255)).convert("RGB").resize((800, 440), Image.LANCZOS)
        pal = extract_palette(np.asarray(img), upscale=2.0)
        self.assertEqual(len(pal.colors_rgb), 2)
        labels = refine_labels(pal.labels, 2.0)
        dark = int(np.argmin(pal.colors_rgb.sum(1)))
        self.assertTrue(all((labels[:, x] == dark).any() for x in range(30, 770, 20)))

    def test_full_canvas_ramp_is_one_gradient_not_bands(self):
        """
        A full-canvas colour ramp must never be posterized into flat bands: it
        is either left to the continuous-tone path or represented exactly, as
        ONE gradient region (pipeline.gradient_regions merges the bands the
        colour clustering cut it into).
        """
        g = np.zeros((300, 600, 3), np.uint8)
        g[:, :, 0] = np.linspace(30, 230, 600)[None, :]
        g[:, :, 1] = 60
        g[:, :, 2] = np.linspace(200, 40, 600)[None, :]
        pal = extract_palette(g)
        if pal.is_flat_art:
            self.assertEqual(len(pal.gradients), 1)
            (k, grad), = pal.gradients.items()
            self.assertGreater(np.mean(pal.labels == k), 0.98)
            ys, xs = np.nonzero(pal.labels == k)
            err = np.abs(grad.evaluate(xs, ys) - g[ys, xs]).max(axis=1)
            self.assertLess(np.percentile(err, 95), 6)

    def test_close_inks_stay_separate(self):
        def draw(d, s):
            d.rectangle([20 * s, 20 * s, 180 * s, 180 * s], fill=(0, 120, 60))
            d.rectangle([220 * s, 20 * s, 380 * s, 180 * s], fill=(0, 150, 80))
        pal = extract_palette(np.asarray(jpeg(antialiased(draw, (400, 200), (255, 255, 255, 255)))))
        self.assertEqual(len(pal.colors_rgb), 3)

    def test_intentional_thin_outline_survives(self):
        def draw(d, s):
            for x in range(20, 380, 90):
                d.rounded_rectangle([x * s, 30 * s, (x + 70) * s, 170 * s], radius=12 * s,
                                    fill=NAVY, outline=YELLOW, width=2 * s)
        img = jpeg(antialiased(draw, (400, 200), WHITE + (255,)), 80).resize((800, 400), Image.LANCZOS)
        pal = extract_palette(np.asarray(img), upscale=2.0)
        self.assertEqual(len(pal.colors_rgb), 3)
        yi = _nearest_index(pal, YELLOW)
        self.assertLess(np.linalg.norm(pal.colors_rgb[yi].astype(int) - np.array(YELLOW)), 50)
        labels = refine_labels(pal.labels, 2.0)
        self.assertTrue(all((labels[y, :] == yi).sum() >= 8 for y in range(100, 300, 10)))

    def test_transparency(self):
        def draw(d, s):
            d.ellipse([20 * s, 20 * s, 180 * s, 180 * s], fill=(230, 57, 70, 255))
        rgba = np.asarray(antialiased(draw, (200, 200), (0, 0, 0, 0)))
        pal = extract_palette(np.ascontiguousarray(rgba[:, :, :3]), rgba[:, :, 3] >= 128)
        self.assertEqual(len(pal.colors_rgb), 1)
        self.assertTrue((pal.labels == -1).any())

    def test_droplets_dissolve_but_small_features_stay(self):
        """
        JPEG droplets (desaturated navy/white blends that match the grey ink)
        stuck to navy letters are dissolved; full stops and letter counters,
        which contrast strongly with their surroundings, are kept.
        """
        grey_ink, droplet = (105, 105, 105), (100, 100, 115)

        def draw(d, s):
            d.rectangle([0, 280 * s, 400 * s, 296 * s], fill=grey_ink)              # grey is a real ink
            for x in range(20, 380, 60):
                d.rectangle([x * s, 40 * s, (x + 30) * s, 200 * s], fill=NAVY)      # letter stem
                d.ellipse([(x + 8) * s, 215 * s, (x + 20) * s, 227 * s], fill=NAVY)  # full stop
                d.rectangle([(x + 12) * s, 100 * s, (x + 18) * s, 112 * s], fill=WHITE)  # counter
                for y in (60, 130, 170):                                            # droplets on the edge
                    d.ellipse([(x + 28) * s, y * s, (x + 33) * s, (y + 4) * s], fill=droplet)
        img = jpeg(antialiased(draw, (400, 300), WHITE + (255,)), 70).resize((800, 600), Image.LANCZOS)
        pal = extract_palette(np.asarray(img), upscale=2.0)
        labels = refine_labels(pal.labels, 2.0)
        grey, navy, white = (_nearest_index(pal, c) for c in (grey_ink, NAVY, WHITE))
        self.assertEqual(int((labels[60:470] == grey).sum()), 0)
        dots = cv2.connectedComponents((labels[425:460] == navy).astype(np.uint8))[0] - 1
        self.assertEqual(dots, 6)
        self.assertTrue(all(labels[212, 2 * x + 30] == white for x in range(20, 380, 60)))

    def test_component_without_established_neighbour_is_kept(self):
        """A speck surrounded only by another speck colour has no absorber: kept, no crash."""
        colors_lab = rgb_to_lab(np.array([[[255, 255, 255]], [[40, 40, 100]], [[200, 40, 40]]], np.uint8)).reshape(-1, 3)
        labels = np.zeros((40, 40), np.int16)
        labels[18:23, 18:23] = 2                       # tiny red patch (not an established ink)...
        labels[20, 20] = 1                             # ...with a navy speck inside it
        rgb = np.full((40, 40, 3), 255, np.uint8)
        rgb[labels == 2] = (200, 40, 40)
        rgb[labels == 1] = (40, 40, 100)
        out = _dissolve_unearned(labels, rgb_to_lab(rgb), rgb, colors_lab, 1.0)
        self.assertEqual(int(out[20, 20]), 1)

    def test_small_text_is_not_erased_by_its_background(self):
        """Regression: dark-olive label text between two palette inks must not turn white."""
        def draw(d, s):
            d.rectangle([0, 0, 600 * s, 150 * s], fill=(0, 0, 0))                 # big black area
            d.rectangle([0, 150 * s, 600 * s, 300 * s], fill=(68, 75, 34))       # big olive area
            for x in range(20, 580, 14):                                          # small text strokes
                d.rectangle([x * s, 330 * s, (x + 3) * s, 345 * s], fill=(40, 45, 22))
        img = np.asarray(jpeg(antialiased(draw, (600, 380), (255, 255, 255, 255)), 85))
        pal = extract_palette(img, upscale=1.0)
        labels = refine_labels(pal.labels, 1.0)
        white = _nearest_index(pal, (255, 255, 255))
        strip = labels[333:343, 20:580]
        self.assertGreater(float(np.mean(strip != white)), 0.15)

    def test_restore_lost_keeps_small_holes(self):
        before = np.ones((40, 40), np.int16)
        before[19:21, 10:30] = 0                      # 2 px slit (a small letter counter)
        erased = before.copy()
        erased[19:21, 10:30] = 1                      # what an over-eager smoothing step does
        restored = restore_lost(before, erased, 3)
        self.assertTrue((restored[19:21, 10:30] == 0).all())
        # a feature that merely shrank is left as the smoothing made it
        shrunk = before.copy()
        shrunk[19:21, 10:15] = 1
        self.assertTrue((restore_lost(before, shrunk, 3) == shrunk).all())
        # real smoothing + restore never loses the slit
        smoothed = restore_lost(before, smooth_labels(before, 2.0), 3)
        self.assertTrue((smoothed[19:21, 10:30] == 0).any())

    def test_despeckle_respects_protected_text(self):
        labels = np.zeros((50, 50), np.int16)
        labels[10:12, 10:12] = 1                       # 4 px dot
        self.assertFalse((despeckle(labels, 10) == 1).any())
        protect = np.zeros_like(labels, bool)
        protect[5:20, 5:20] = True
        self.assertTrue((despeckle(labels, 10, protect) == 1).any())

    def test_unify_text_colours_per_word(self):
        colors_lab = rgb_to_lab(np.array([[[255, 255, 255]], [[0, 0, 0]], [[68, 75, 34]]], np.uint8)).reshape(-1, 3)
        labels = np.zeros((40, 100), np.int16)
        labels[10:30, 10:40] = 1                       # word in black ...
        labels[10:30, 50:60] = 2                       # ... with one olive letter
        out = unify_text_colours(labels, colors_lab, [(5, 5, 70, 30)])
        self.assertTrue((out[10:30, 50:60] == 1).all())
        # dark text on an olive BACKGROUND must not merge into the background
        bg = np.full((40, 100), 2, np.int16)
        bg[10:30, 10:40] = 1
        out = unify_text_colours(bg, colors_lab, [(5, 5, 70, 30)])
        self.assertTrue((out[10:30, 10:40] == 1).all())

    def test_unify_text_colours_leaves_overlapping_graphic_alone(self):
        """
        A light-green figure behind dark-green lettering (one similarity group)
        crosses the word box: it continues outside the box, so it is not part
        of the word and keeps its colour. A light letter inside the box is still
        unified.
        """
        colors_lab = rgb_to_lab(np.array([[[255, 255, 255]], [[0, 147, 84]], [[144, 200, 167]]],
                                         np.uint8)).reshape(-1, 3)
        labels = np.zeros((120, 200), np.int16)
        labels[40:80, 10:120] = 1                      # the word, dark green
        labels[0:120, 130:160] = 2                     # a figure crossing the box, light green
        labels[50:70, 30:50] = 2                       # a counter in the word showing the figure
        out = unify_text_colours(labels, colors_lab, [(5, 38, 190, 44)])
        self.assertTrue((out[0:120, 130:160] == 2).all())
        self.assertTrue((out[50:70, 30:50] == 2).all())
        # A light letter in a shade that exists only in the text is still unified
        # (when the shade is also a large graphic's colour it is kept: two-tone).
        word = np.zeros((120, 200), np.int16)
        word[40:80, 10:120] = 1
        word[40:80, 170:185] = 2
        out = unify_text_colours(word, colors_lab, [(5, 38, 190, 44)])
        self.assertTrue((out[40:80, 170:185] == 1).all())

    def test_unify_text_colours_keeps_a_graphic_seen_through_an_open_letter(self):
        """
        A light-green figure behind a dark-green word, seen through the open
        lower counter of an 's': cut off from the figure by the stroke, inside
        the box, touching the white background. It is the figure's colour (large
        outside the word), so it keeps it (it was painted dark green).
        """
        colors_lab = rgb_to_lab(np.array([[[255, 255, 255]], [[0, 147, 84]], [[144, 200, 167]]],
                                         np.uint8)).reshape(-1, 3)
        labels = np.zeros((200, 300), np.int16)
        labels[0:200, 200:260] = 2                     # the figure, mostly outside the word box
        labels[60:120, 150:230] = 1                    # the letter's stroke over the figure
        labels[95:110, 160:200] = 2                    # figure seen through the open counter
        labels[95:110, 150:160] = 0                    # ... open to the left (white background)
        out = unify_text_colours(labels, colors_lab, [(140, 55, 100, 70)])
        self.assertTrue((out[95:110, 160:200] == 2).all())

    def test_unify_text_colours_leaves_a_highlight_ramp_alone(self):
        """
        White letters on a red tile whose corner has a glossy highlight: bands
        stepping from red to pale pink. Each band is within the similarity
        threshold of the next, so the group chains red to white; the word box
        covers the whole tile. The bands are not the letters' ink and must keep
        their colours (the corner turned white).
        """
        ramp = [(226, 8, 19), (255, 255, 255), (219, 57, 37), (235, 95, 65), (239, 124, 92),
                (242, 150, 119), (246, 176, 150)]
        colors_lab = rgb_to_lab(np.array(ramp, np.uint8)[:, None, :]).reshape(-1, 3)
        labels = np.zeros((120, 240), np.int16)              # the red tile
        labels[30:90, 20:40] = 1                             # white letters
        labels[30:90, 60:80] = 1
        yy, xx = np.mgrid[:120, :240]
        diag = (xx - 140) + (60 - yy)                        # distance into the top-right corner
        for k, lo in zip(range(2, 7), range(0, 100, 20)):
            labels[(diag >= lo) & (diag < lo + 20) & (yy >= 5) & (xx <= 234)] = k
        before = labels.copy()
        out = unify_text_colours(labels, colors_lab, [(0, 0, 240, 120)])
        np.testing.assert_array_equal(out, before)

    def test_small_eye_colours_survive(self):
        """
        A cartoon eye at low resolution: a white patch with a light-blue iris
        and a black pupil inside a grey head. Both small solid colours keep
        their own palette entries (they were dropped as below the cluster
        share, or dissolved as halo / ringing of the black outline).
        """
        def draw(d, s):
            d.rectangle([0, 0, 400 * s, 300 * s], fill=(217, 217, 217))
            for cx in (150, 250):
                d.ellipse([(cx - 14) * s, 120 * s, (cx + 14) * s, 170 * s], fill=(255, 255, 255),
                          outline=(20, 20, 20), width=2 * s)
                d.ellipse([(cx - 8) * s, 136 * s, (cx + 8) * s, 160 * s], fill=(180, 220, 240))
                d.ellipse([(cx - 3) * s, 143 * s, (cx + 3) * s, 153 * s], fill=(20, 20, 20))
        img = np.asarray(antialiased(draw, (400, 300), (217, 217, 217, 255)).convert("RGB"))
        pal = extract_palette(img)
        rgb = [tuple(int(v) for v in c) for c in pal.colors_rgb]
        self.assertTrue(any(min(c) > 240 for c in rgb), rgb)                       # white
        self.assertTrue(any(c[2] - c[0] > 40 for c in rgb), rgb)                    # light blue

    def test_assign_labels_with_fixed_palette(self):
        def draw(d, s):
            d.ellipse([10 * s, 10 * s, 90 * s, 90 * s], fill=NAVY)
        img = np.asarray(antialiased(draw, (100, 100), WHITE + (255,)).convert("RGB"))
        pal = extract_palette(img)
        big = np.asarray(Image.fromarray(img).resize((300, 300), Image.LANCZOS))
        labels = assign_labels(big, np.ones((300, 300), bool), pal.colors_lab, 3.0)
        self.assertEqual(set(np.unique(labels)), {0, 1})

    def test_speck_and_sigma_scale_with_upscale(self):
        self.assertLess(speck_size(1.0), speck_size(3.0))
        self.assertLess(edge_sigma(1.0), edge_sigma(4.0))


if __name__ == "__main__":
    unittest.main()
