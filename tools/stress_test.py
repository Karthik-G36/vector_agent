#!/usr/bin/env python3
"""
Stress test against a KNOWN right answer.

Real inputs have no ground truth, and the pipeline's own critic compares the
vector with the (noisy) label map. Here clean artwork is drawn, damaged the way
real inputs are (downscaled, JPEG-compressed), vectorized, and the SVG is
compared with the CLEAN artwork — so every tuned threshold can be checked on
many fonts, sizes and compression levels, and two code versions can be compared.

  python tools/stress_test.py generate --data stress_data
  python tools/stress_test.py run      --data stress_data --out stress_new
  python tools/stress_test.py compare  stress_old stress_new

generate: for each font x width x (JPEG quality | jagged), writes <case>.jpg (the input)
          and <case>.json (how to redraw the clean artwork at any size).
run:      vectorizes every input with the pipeline in THIS checkout and scores
          the SVG against the clean artwork rendered at 2x the input size:
            edge_de   mean CIELAB dE in a band around the true edges
                      (shape accuracy where it matters: outlines)
            bad_pct   share of pixels off by more than 25 dE (visibly wrong)
            wobble    95th-percentile outline wobble, source px
            missing / holes / text: the critic's counts
compare:  prints both runs side by side with the mean per column.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FONTS = ["arialbd.ttf", "ariali.ttf", "georgia.ttf", "bahnschrift.ttf", "comicbd.ttf", "cambriai.ttf"]
FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]
WIDTHS = [500, 1000]
QUALITIES = [45, 85]
JAG_QUALITY = 75
INKS = [(38, 35, 102), (200, 30, 40), (0, 120, 70), (30, 30, 30), (230, 140, 20)]
BASE_W, BASE_H = 600, 300           # artwork coordinate space
SUPERSAMPLE = 4


def _font_path(name: str) -> Path | None:
    for d in FONT_DIRS:
        if (d / name).exists():
            return d / name
    return None


def draw_clean(spec: dict, width: int, resample=Image.LANCZOS) -> Image.Image:
    """The clean artwork at `width` px wide, anti-aliased by supersampling (NEAREST: jagged edges)."""
    s = width / BASE_W * SUPERSAMPLE
    w, h = int(round(BASE_W * s)), int(round(BASE_H * s))
    img = Image.new("RGB", (w, h), tuple(spec["background"]))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(spec["font"], int(spec["size1"] * s))
    d.text((40 * s, 30 * s), spec["line1"], font=font, fill=tuple(spec["ink1"]))
    font2 = ImageFont.truetype(spec["font"], int(spec["size2"] * s))
    d.text((40 * s, 150 * s), spec["line2"], font=font2, fill=tuple(spec["ink2"]))
    d.ellipse([440 * s, 160 * s, 540 * s, 260 * s], fill=tuple(spec["ink2"]))
    d.polygon([(470 * s, 40 * s), (560 * s, 130 * s), (400 * s, 120 * s)], fill=tuple(spec["ink1"]))
    star = []
    for k in range(10):
        r = (45 if k % 2 == 0 else 18) * s
        a = np.pi / 2 + k * np.pi / 5
        star.append((330 * s + r * np.cos(a), 245 * s - r * np.sin(a)))
    d.polygon(star, fill=tuple(spec["ink1"]))
    return img.resize((int(round(BASE_W * width / BASE_W)), int(round(BASE_H * width / BASE_W))), resample)


def generate(data: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    n = 0
    for fname in FONTS:
        fp = _font_path(fname)
        if fp is None:
            print(f"  font {fname} not found - skipped")
            continue
        ink1, ink2 = rng.sample(INKS, 2)
        spec = {"font": str(fp), "line1": "MARTIN HASSLER", "line2": "Tankbau 2024",
                "size1": 62, "size2": 48, "ink1": ink1, "ink2": ink2,
                "background": [255, 255, 255]}
        for width in WIDTHS:
            for q in QUALITIES:
                case = f"{Path(fname).stem}_w{width}_q{q}"
                draw_clean(spec, width).save(data / f"{case}.jpg", "JPEG", quality=q)
                (data / f"{case}.json").write_text(json.dumps({**spec, "width": width, "quality": q}))
                n += 1
            # Jagged: no anti-aliasing (like a logo exported without smoothing), then JPEG.
            case = f"{Path(fname).stem}_w{width}_jag"
            draw_clean(spec, width, Image.NEAREST).save(data / f"{case}.jpg", "JPEG", quality=JAG_QUALITY)
            (data / f"{case}.json").write_text(json.dumps({**spec, "width": width, "quality": JAG_QUALITY,
                                                           "jagged": True}))
            n += 1
    print(f"generated {n} cases in {data}")


def _edge_band(gt: np.ndarray, radius: int) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge = (cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 20).astype(np.uint8)
    return cv2.dilate(edge, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0


def score_case(svg: Path, spec: dict) -> dict:
    from pipeline.geometry_metrics import outline_wobble
    from pipeline.palette import rgb_to_lab
    from pipeline.quality import render_svg

    w = spec["width"] * 2
    gt = np.asarray(draw_clean(spec, w))
    h = gt.shape[0]
    rgba = render_svg(str(svg), w, h).astype(np.float32)
    a = rgba[..., 3:4] / 255.0
    out = np.clip(rgba[..., :3] * a + 255 * (1 - a), 0, 255).astype(np.uint8)
    d = np.linalg.norm(rgb_to_lab(gt) - rgb_to_lab(out), axis=2)
    band = _edge_band(gt, 3)
    text = svg.read_text(encoding="utf-8")
    import re
    vb = re.search(r'viewBox="0 0 ([\d.]+)', text)
    source_px = float(vb.group(1)) / spec["width"] if vb else 1.0
    return {"edge_de": round(float(d[band].mean()), 3), "bad_pct": round(float((d > 25).mean() * 100), 3),
            **outline_wobble(text, source_px)}


def run(data: Path, out: Path, only: str | None = None) -> None:
    from pipeline.run import PipelineConfig, run_pipeline

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    prev = out / "stress.json"
    keep = [r for r in json.loads(prev.read_text())] if (only and prev.exists()) else []
    for spec_file in sorted(data.glob("*.json")):
        if only and only not in spec_file.stem:
            continue
        keep = [r for r in keep if r["case"] != spec_file.stem]
        spec = json.loads(spec_file.read_text())
        img = spec_file.with_suffix(".jpg")
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_pipeline(img, out / "svg", PipelineConfig(engine="smart"))
        except Exception as exc:
            print(f"{img.stem:28s} FAILED: {type(exc).__name__}: {exc}")
            rows.append({"case": img.stem, "error": str(exc)})
            continue
        rep = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
        m = (rep.get("quality") or {}).get("metrics", {})
        row = {"case": img.stem, **score_case(Path(result["svg"]), spec),
               "missing": m.get("missing", 0), "holes": m.get("lost_holes", 0),
               "text_bad": m.get("text_mismatch", 0), "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"{row['case']:28s} edge dE {row['edge_de']:6.2f}  bad {row['bad_pct']:5.2f}%  "
              f"wobble {row['wobble_p95']:.3f}  missing {row['missing']} holes {row['holes']} "
              f"text {row['text_bad']}  {row['sec']:.0f}s")
    (out / "stress.json").write_text(json.dumps(keep + rows, indent=2))


def compare(a_dir: Path, b_dir: Path) -> None:
    a = {r["case"]: r for r in json.loads((a_dir / "stress.json").read_text())}
    b = {r["case"]: r for r in json.loads((b_dir / "stress.json").read_text())}
    keys = ["edge_de", "bad_pct", "wobble_p95", "missing", "holes", "text_bad"]
    print(f"{'case':28s} " + " ".join(f"{k:>17s}" for k in keys))
    tot = {k: [[], []] for k in keys}
    for case in sorted(set(a) & set(b)):
        ra, rb = a[case], b[case]
        if "error" in ra or "error" in rb:
            print(f"{case:28s} error: {ra.get('error', '')} | {rb.get('error', '')}")
            continue
        cells = []
        for k in keys:
            tot[k][0].append(ra[k])
            tot[k][1].append(rb[k])
            cells.append(f"{ra[k]:>7.3g} -> {rb[k]:<7.3g}")
        print(f"{case:28s} " + " ".join(cells))
    print(f"{'MEAN':28s} " + " ".join(f"{np.mean(v[0]):>7.3g} -> {np.mean(v[1]):<7.3g}" for v in tot.values()))


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--data", default="stress_data")
    r = sub.add_parser("run")
    r.add_argument("--data", default="stress_data")
    r.add_argument("--out", default="stress_out")
    r.add_argument("--only", help="run only cases whose name contains this text (merged into --out)")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "generate":
        generate(Path(args.data))
    elif args.cmd == "run":
        run(Path(args.data), Path(args.out), args.only)
    else:
        compare(Path(args.a), Path(args.b))


if __name__ == "__main__":
    main()
