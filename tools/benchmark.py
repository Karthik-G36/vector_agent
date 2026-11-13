#!/usr/bin/env python3
"""
Benchmark: run images through one or more engines and tabulate the quality
reports (the same objective checks the smart engine uses to repair itself).

Usage:
  python tools/benchmark.py IMAGE [IMAGE ...] [--engines smart,inkscape,vtracer] [--out bench_out]

Prints one row per image x engine: quality score, pixel accuracy, edge error,
missing regions, filled holes, text verified, shapes, SVG size, run time.
Writes bench_out/benchmark.json with every row.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from pipeline.run import PipelineConfig, run_pipeline  # noqa: E402


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--engines", default="smart")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--repair-rounds", type=int, default=2)
    ap.add_argument("--verbose", action="store_true", help="show the pipeline log")
    args = ap.parse_args()

    rows = []
    header = (f"{'image':28s} {'engine':9s} {'score':>6s} {'acc%':>7s} {'edge':>5s} {'miss':>5s} "
              f"{'holes':>5s} {'text':>6s} {'shapes':>6s} {'KB':>6s} {'sec':>5s}")
    print(header)
    print("-" * len(header))
    for image in args.images:
        path = Path(image)
        for engine in args.engines.split(","):
            out = Path(args.out) / engine
            cfg = PipelineConfig(engine=engine, repair_rounds=args.repair_rounds)
            t0 = time.time()
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(sys.stdout if args.verbose else log):
                    result = run_pipeline(path, out, cfg)
            except Exception as exc:
                print(f"{path.name[:28]:28s} {engine:9s} FAILED: {type(exc).__name__}: {exc}")
                rows.append({"image": path.name, "engine": engine, "error": str(exc)})
                continue
            secs = time.time() - t0
            report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
            q = report.get("quality") or {}
            m = q.get("metrics", {})
            text = (f"{m.get('text_checked', 0) - m.get('text_mismatch', 0)}/{m.get('text_checked', 0)}"
                    if m.get("text_checked") else "-")
            row = {"image": path.name, "engine": result["tracer"], "score": q.get("score"),
                   "seconds": round(secs, 1), **m}
            rows.append(row)
            used = result["tracer"].split(" ")[0].lower()[:9]
            if not q:   # continuous-tone image: routed to Inkscape, palette checks do not apply
                print(f"{path.name[:28]:28s} {used:9s} {'n/a':>6s}  (photo / gradient - not verified)"
                      f"{'':>32s} {secs:5.0f}")
                continue
            print(f"{path.name[:28]:28s} {used:9s} {q.get('score', 0):6.1f} "
                  f"{100 * m.get('pixel_accuracy', 0):7.2f} {m.get('edge_error_px', 0):5.2f} "
                  f"{m.get('missing', 0):5d} {m.get('lost_holes', 0):5d} {text:>6s} "
                  f"{m.get('paths', 0):6d} {m.get('svg_kb', 0):6.0f} {secs:5.0f}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
