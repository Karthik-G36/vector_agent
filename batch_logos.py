#!/usr/bin/env python3
"""
Batch-vectorize every image listed in archive/LogoDatabase.csv.

Reads the `fileName` column, looks each file up in archive/Logos/, and runs
`main.py` on them one by one (one subprocess per image, so a crash or hang on
one logo never stops the batch).

Usage (from the vector_agent folder, venv active):
    python batch_logos.py                      # all logos
    python batch_logos.py --limit 5            # smoke test on the first 5
    python batch_logos.py --start 200          # resume from CSV row 200
    python batch_logos.py --force              # redo logos that already have an SVG
    python batch_logos.py --workers 2          # 2 images in parallel
    python batch_logos.py -- --engine smart --no-enhance   # extra flags passed to main.py

Output:
    output/logo_batch/<name>.svg / .eps / _report.json   per logo
    output/logo_batch/_logs/<name>.log                   full pipeline log per logo
    output/logo_batch/_batch_results.csv                 status of every logo
Re-running skips logos whose SVG already exists, so an interrupted run resumes.
"""
import argparse
import csv
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "archive" / "LogoDatabase.csv"
DEFAULT_IMAGES = HERE / "archive" / "Logos"
DEFAULT_OUT = HERE / "output" / "logo_batch"


def read_filenames(csv_path: Path) -> list[str]:
    """Second column ('fileName') of the CSV, de-duplicated, order preserved."""
    names: list[str] = []
    seen: set[str] = set()
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader, None)  # header: logoName,fileName
        for row in reader:
            if len(row) < 2:
                continue
            name = row[1].strip()
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


def process(img: Path, out_dir: Path, log_dir: Path, timeout: int, extra: list[str]) -> tuple[str, float, str]:
    """Run main.py on one image. Returns (status, seconds, detail)."""
    svg = out_dir / f"{img.stem}.svg"
    log = log_dir / f"{img.stem}.log"
    cmd = [sys.executable, str(HERE / "main.py"), str(img), "-o", str(out_dir), *extra]
    env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}
    t0 = time.time()
    try:
        with open(log, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.run(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT,
                                  timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - t0, f">{timeout}s"
    dt = time.time() - t0
    if proc.returncode != 0:
        return "failed", dt, f"exit {proc.returncode} (see {log.name})"
    if not svg.exists():
        return "failed", dt, "no SVG produced"
    return "ok", dt, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES, help="Folder holding the logo files")
    ap.add_argument("--output-dir", "-o", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--start", type=int, default=0, help="Skip the first N CSV entries")
    ap.add_argument("--limit", type=int, default=None, help="Process at most N entries")
    ap.add_argument("--force", action="store_true", help="Re-run logos that already have an SVG")
    ap.add_argument("--workers", type=int, default=1, help="Images processed in parallel (default 1)")
    ap.add_argument("--timeout", type=int, default=900, help="Per-image timeout in seconds (default 900)")
    ap.add_argument("extra", nargs="*", help="Extra flags for main.py, after a literal --")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    names = read_filenames(args.csv)
    names = names[args.start:]
    if args.limit is not None:
        names = names[: args.limit]

    out_dir: Path = args.output_dir
    log_dir = out_dir / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "_batch_results.csv"

    total = len(names)
    print(f"{total} logos from {args.csv.name} -> {out_dir}")

    results: list[tuple[str, str, float, str]] = []
    lock = Lock()
    counter = {"n": 0}

    def work(name: str) -> None:
        img = args.images / name
        if not img.exists():
            status, dt, detail = "missing", 0.0, "file not in images folder"
        elif not args.force and (out_dir / f"{img.stem}.svg").exists():
            status, dt, detail = "skipped", 0.0, "SVG already exists"
        else:
            status, dt, detail = process(img, out_dir, log_dir, args.timeout, args.extra)
        with lock:
            counter["n"] += 1
            results.append((name, status, round(dt, 1), detail))
            print(f"[{counter['n']}/{total}] {status:<8} {name} ({dt:.0f}s) {detail}")

    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            list(pool.map(work, names))
    except KeyboardInterrupt:
        print("\nInterrupted - re-run the same command to resume.")
    finally:
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["fileName", "status", "seconds", "detail"])
            w.writerows(results)

    summary: dict[str, int] = {}
    for _, status, _, _ in results:
        summary[status] = summary.get(status, 0) + 1
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min: {summary}")
    print(f"Results: {results_csv}")


if __name__ == "__main__":
    main()
