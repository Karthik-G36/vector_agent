#!/usr/bin/env python3
"""
Vectorize a few sample images from every folder of the test libraries.

Walks archive/logo-testing-library and archive/Logos_2K_300dpi recursively,
picks N raster images (default 2) from each folder that contains any, and runs
main.py on them. The folder structure is mirrored in the output, e.g.

  archive/logo-testing-library/logo-testing-library/png-2k/01-basic-logos/BAS-01.png
    -> output/library_samples/logo-testing-library/logo-testing-library/png-2k/01-basic-logos/BAS-01.svg

Usage (from the vector_agent folder, venv active):
    python batch_library_samples.py                  # 2 per folder
    python batch_library_samples.py --per-folder 3
    python batch_library_samples.py --random --seed 7   # random pick instead of first N
    python batch_library_samples.py --dry-run           # list what would run
    python batch_library_samples.py --force             # redo existing SVGs
    python batch_library_samples.py -- --engine smart   # extra flags go to main.py

Re-running skips images that already have an SVG, so an interrupted run resumes.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "archive"
DEFAULT_LIBRARIES = ["logo-testing-library", "Logos_2K_300dpi"]
DEFAULT_OUT = HERE / "output" / "library_samples"
RASTER = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".gif"}


def pick_samples(root: Path, per_folder: int, shuffle: bool, rng: random.Random,
                 exclude: set[str]) -> list[Path]:
    """Up to `per_folder` raster images from every folder under root (recursive)."""
    picked: list[Path] = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in exclude]
        imgs = sorted(Path(folder, f) for f in files if Path(f).suffix.lower() in RASTER)
        if not imgs:
            continue
        if shuffle:
            imgs = rng.sample(imgs, min(per_folder, len(imgs)))
        else:
            imgs = imgs[:per_folder]
        picked.extend(sorted(imgs))
    return sorted(picked)


def run_one(img: Path, out_dir: Path, log_file: Path, timeout: int, extra: list[str]) -> tuple[str, float, str]:
    cmd = [sys.executable, str(HERE / "main.py"), str(img), "-o", str(out_dir), *extra]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    t0 = time.time()
    try:
        with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.run(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT,
                                  timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - t0, f">{timeout}s"
    dt = time.time() - t0
    if proc.returncode != 0:
        return "failed", dt, f"exit {proc.returncode} (see {log_file.name})"
    if not (out_dir / f"{img.stem}.svg").exists():
        return "failed", dt, "no SVG produced"
    return "ok", dt, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libraries", nargs="+", default=DEFAULT_LIBRARIES,
                    help="Folder names inside archive/ (or absolute paths) to scan")
    ap.add_argument("--per-folder", type=int, default=2, help="Images to take from each folder (default 2)")
    ap.add_argument("--random", action="store_true", help="Pick randomly instead of the first N by name")
    ap.add_argument("--seed", type=int, default=42, help="Seed for --random (default 42)")
    ap.add_argument("--exclude-dirs", nargs="*", default=["logo-previews"],
                    help="Folder names to skip (default: logo-previews, which only holds contact sheets)")
    ap.add_argument("--output-dir", "-o", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="Re-run images that already have an SVG")
    ap.add_argument("--dry-run", action="store_true", help="Only list the selected images")
    ap.add_argument("--timeout", type=int, default=900, help="Per-image timeout in seconds (default 900)")
    ap.add_argument("extra", nargs="*", help="Extra flags for main.py, after a literal --")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    rng = random.Random(args.seed)
    images: list[Path] = []
    for lib in args.libraries:
        root = Path(lib) if Path(lib).is_absolute() else ARCHIVE / lib
        if not root.is_dir():
            print(f"Warning: library folder not found: {root}", file=sys.stderr)
            continue
        images.extend(pick_samples(root, args.per_folder, args.random, rng,
                              {d.lower() for d in args.exclude_dirs}))

    total = len(images)
    print(f"{total} images selected ({args.per_folder} per folder) -> {args.output_dir}")

    results: list[tuple[str, str, float, str]] = []
    for i, img in enumerate(images, 1):
        rel = img.relative_to(ARCHIVE)
        out_dir = args.output_dir / rel.parent  # mirror the source folder structure
        if args.dry_run:
            print(f"[{i}/{total}] {rel}")
            continue
        if not args.force and (out_dir / f"{img.stem}.svg").exists():
            status, dt, detail = "skipped", 0.0, "SVG already exists"
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            status, dt, detail = run_one(img, out_dir, out_dir / f"{img.stem}.log", args.timeout, args.extra)
        results.append((str(rel), status, round(dt, 1), detail))
        print(f"[{i}/{total}] {status:<8} {rel} ({dt:.0f}s) {detail}")

    if args.dry_run:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = args.output_dir / "_results.csv"
    with open(results_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "status", "seconds", "detail"])
        w.writerows(results)
    summary: dict[str, int] = {}
    for _, status, _, _ in results:
        summary[status] = summary.get(status, 0) + 1
    print(f"\nDone: {summary}\nResults: {results_csv}")


if __name__ == "__main__":
    main()
