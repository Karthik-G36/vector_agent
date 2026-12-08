"""Edges against a transparent background / a lower colour: no fringe of other layers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unittest

import cv2
import numpy as np

import helpers  # noqa: F401  (puts the project root on sys.path)
from pipeline.quality import edge_fringe
from pipeline.smart import layer_mask
from pipeline.vectorize import _bleed_edges


def _crest(ring: int) -> np.ndarray:
    """Transparent canvas, a 60x60 square of colour 0 outlined by `ring` px of colour 1."""
    labels = np.full((100, 100), -1, np.int16)
    labels[20:80, 20:80] = 1
    labels[20 + ring:80 - ring, 20 + ring:80 - ring] = 0
    return labels


class LayerMaskTests(unittest.TestCase):
    def test_lower_layer_stays_back_from_the_transparent_edge(self):
        labels = _crest(10)
        m = layer_mask(labels, 0, px_scale=1.0)               # pull back = 3 px
        self.assertFalse(m[20:23, 20:80].any(), "lower layer reaches the outer edge")
        self.assertTrue(m[24:76, 24:76].all(), "lower layer must still run under the outline")
        np.testing.assert_array_equal(layer_mask(labels, 1, 1.0), labels == 1)   # top layer: own pixels

    def test_thin_outline_keeps_overlap_on_its_inner_half(self):
        labels = _crest(2)
        m = layer_mask(labels, 0, px_scale=1.0)
        self.assertFalse(m[20, 30:70].any())                  # outer pixel row: not under
        self.assertTrue(m[21, 30:70].all())                   # inner row of the 2 px outline: under

    def test_opaque_image_keeps_full_stack_for_the_background_layer(self):
        labels = np.zeros((60, 60), np.int16)
        labels[20:40, 20:40] = 1
        self.assertTrue(layer_mask(labels, 0, 1.0).all())

    def test_middle_layer_stays_back_from_an_edge_between_top_and_bottom(self):
        """White box (2) on red (0), yellow (1) elsewhere: yellow must not reach the white/red edge."""
        labels = np.zeros((80, 120), np.int16)
        labels[:, 60:] = 1
        labels[20:60, 20:50] = 2                              # white box inside the red half
        m1 = layer_mask(labels, 1, px_scale=1.0)
        box = np.zeros(labels.shape, bool)
        box[20:60, 20:50] = True
        edge = box & ~(cv2.erode(box.astype(np.uint8), np.ones((5, 5))) > 0)   # 2 px strip along the box edge
        self.assertFalse(m1[edge].any(), "yellow reaches the edge between the white box and the red")
        m0 = layer_mask(labels, 0, px_scale=1.0)
        self.assertTrue(m0[20:60, 20:50].all(), "red must stay under the white box (no seam)")


class BleedTests(unittest.TestCase):
    def test_edge_colours_are_bled_not_blended_with_white(self):
        yy, xx = np.mgrid[:80, :80]
        r = np.hypot(yy - 40, xx - 40)
        alpha = np.clip((20.5 - r) * 255, 0, 255).astype(np.uint8)    # anti-aliased disk
        rgba = np.zeros((80, 80, 4), np.uint8)
        rgba[..., :3] = (200, 30, 30)
        rgba[..., 3] = alpha
        out = _bleed_edges(rgba)
        band = (r > 19) & (r < 30)
        self.assertTrue((out[band] == (200, 30, 30)).all(), "edge band must keep the shape colour")
        self.assertTrue((out[r > 34] == 255).all(), "far background stays white")


class FringeMetricTests(unittest.TestCase):
    def test_fringe_detects_a_ring_of_another_colour(self):
        src = np.zeros((80, 80, 3), np.uint8)
        opaque = np.zeros((80, 80), bool)
        opaque[20:60, 20:60] = True
        render = np.zeros((80, 80, 4), np.uint8)
        render[20:60, 20:60, 3] = 255
        self.assertEqual(edge_fringe(render, src, opaque)["edge_fringe_pct"], 0.0)
        ring = opaque & ~(cv2.erode(opaque.astype(np.uint8), np.ones((3, 3))) > 0)
        render[ring, :3] = (250, 200, 40)                     # yellow ring around a black square
        self.assertGreater(edge_fringe(render, src, opaque)["edge_fringe_pct"], 30.0)


if __name__ == "__main__":
    unittest.main()
