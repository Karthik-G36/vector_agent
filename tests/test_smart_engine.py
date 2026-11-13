"""End-to-end: smart engine, quality critic, regions, review parsing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import has_inkscape, has_potrace, synthetic_logo
from pipeline.quality import Issue, QualityReport
from pipeline.regions import build_regions, count_holes, feature_scale
from pipeline.review import parse_issues
from pipeline.smart import DetailRegion, escalate, worth_repairing


class RegionTests(unittest.TestCase):
    def test_count_holes(self):
        m = np.zeros((50, 50), bool)
        m[10:40, 10:40] = True
        m[15:20, 15:20] = False
        m[25:35, 25:35] = False
        self.assertEqual(count_holes(m), 2)

    def test_feature_scale_upscales_tiny_counters_only(self):
        labels = np.zeros((400, 400), np.int16)
        for x in range(20, 380, 30):                 # letters with 2 px slit counters
            labels[100:130, x:x + 16] = 1
            labels[113:115, x + 4:x + 12] = 0
        factor, stats = feature_scale(labels)
        self.assertGreater(factor, 1.5)
        big = np.zeros((400, 400), np.int16)
        big[100:300, 100:300] = 1
        self.assertEqual(feature_scale(big)[0], 1.0)

    def test_build_regions(self):
        labels = np.zeros((60, 60), np.int16)
        labels[10:50, 10:50] = 1
        labels[20:30, 20:30] = 0
        regions = build_regions(labels)
        ring = [r for r in regions if r.label == 1][0]
        self.assertEqual(ring.holes, 1)


class RepairPlanningTests(unittest.TestCase):
    def test_escalate_creates_and_upgrades_regions(self):
        issue = Issue("lost_hole", (100, 100, 20, 20), "medium", area=400)
        first = escalate([], [issue], (1000, 1000))
        self.assertEqual(len(first), 1)
        second = escalate(first, [issue], (1000, 1000))
        self.assertGreater(second[0].factor, first[0].factor)
        self.assertEqual(second[0].turdsize, 0)

    def test_texture_specks_are_not_repaired(self):
        self.assertFalse(worth_repairing(Issue("missing", (0, 0, 3, 3), "medium", area=5), 2.0))
        self.assertTrue(worth_repairing(Issue("text_mismatch", (0, 0, 30, 10), "high"), 2.0))

    def test_detail_region_overlap(self):
        a, b = DetailRegion(0, 0, 10, 10, 2), DetailRegion(9, 9, 5, 5, 2)
        self.assertTrue(a.overlaps(b))


class ReviewParsingTests(unittest.TestCase):
    def test_parse_issues_clamps_and_converts(self):
        payload = {"issues": [{"bbox": [0.1, 0.2, 0.3, 0.4], "problem": "letter missing", "severity": "high"},
                              {"bbox": [0.5, 0.5, 0.4, 0.6]},              # invalid (x1 < x0)
                              {"bbox": "nope"}, "garbage"]}
        issues = parse_issues(payload, (1000, 500))
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].bbox, (100, 100, 200, 100))
        self.assertEqual(issues[0].kind, "vlm")


@unittest.skipUnless(has_inkscape() and has_potrace(), "needs Inkscape and the Potrace CLI")
class SmartEngineEndToEnd(unittest.TestCase):
    def test_synthetic_logo(self):
        from pipeline.run import PipelineConfig, run_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "logo.jpg"
            synthetic_logo(src)
            result = run_pipeline(src, Path(tmp) / "out", PipelineConfig(engine="smart"))
            report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
            q = report["quality"]
            self.assertGreaterEqual(q["score"], 95.0)
            self.assertGreaterEqual(q["metrics"]["pixel_accuracy"], 0.99)
            self.assertEqual(q["metrics"]["lost_holes"], 0)
            self.assertEqual(q["metrics"]["missing"], 0)
            svg = Path(result["svg"]).read_text(encoding="utf-8")
            self.assertIn('width="480"', svg)
            self.assertNotIn("<image", svg)
            self.assertIn(" A", svg)          # the ring / counters became exact arcs

    def test_critic_detects_filled_hole(self):
        """Fill a counter in the SVG by hand: the critic must report it."""
        from pipeline import quality
        from pipeline.palette import analyze_image
        from pipeline.smart import SmartInput, trace
        from pipeline.svg_utils import read_path_groups
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "logo.png"
            synthetic_logo(src)
            pal = analyze_image(str(src))
            svg = Path(tmp) / "t.svg"
            trace(SmartInput(str(src), pal, 1.0, False), str(svg), [])
            good = quality.evaluate(str(svg), pal.labels, pal.colors_lab)
            self.assertEqual(good.metrics["lost_holes"], 0)
            # Draw an extra navy disc over the first counter
            text = svg.read_text(encoding="utf-8")
            navy = "#{:02x}{:02x}{:02x}".format(*pal.colors_rgb[1])
            text = text.replace("</svg>", f'<circle cx="60" cy="90" r="14" fill="{navy}"/></svg>')
            svg.write_text(text, encoding="utf-8")
            bad = quality.evaluate(str(svg), pal.labels, pal.colors_lab)
            self.assertGreaterEqual(bad.metrics["lost_holes"], 1)
            self.assertLess(bad.score, good.score)


if __name__ == "__main__":
    unittest.main()
