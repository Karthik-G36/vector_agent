#!/usr/bin/env python3
"""
Vector Agent — Image to Vector Pipeline
Usage: python main.py <image_path> [options]

Accepts: PNG, JPG, JPEG, WEBP, BMP, TIFF, TIF, GIF
Pipeline:
  1. Enhance: resize to working size + bilateral filter (or gpt-image-1 when --call-agent)
  2. Upscale with Real-ESRGAN first (--use-realesrgan / USE_REALESRGAN=true)
  3. Remove background (--remove-bg / REMOVE_BG=true)
  4. Analyse: halo-free palette, feature-size upscale (thin strokes, small
     letter counters), text detection (OCR, optional)
  5. Trace with an engine (--engine / VECTOR_ENGINE):
       smart    (default when Potrace is installed) — exact primitives + Potrace per
                colour layer, small text traced at higher resolution, then a
                verify-and-repair loop (missing letters, filled holes, OCR checks)
       inkscape — Inkscape bitmap tracer on the cleaned image
       vtracer  — vtracer on the cleaned image (--use-vtracer / USE_VTRACER=true)
     Every engine writes a quality report (<name>_report.json).
  6. Convert SVG to EPS via Inkscape

Output SVG/EPS keep the input's width/height and transparency.

CLI flags override the matching .env variable for that run.
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from pipeline.run import PipelineConfig, run_pipeline

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".gif"}


def _env_bool(key: str, default: bool = False) -> bool:
    return os.getenv(key, str(default)).lower() == "true"


def _resolve(arg_value, env_key: str, default: bool = False) -> bool:
    """CLI arg > env var > default."""
    if arg_value is not None:
        return arg_value
    return _env_bool(env_key, default)


def main() -> None:
    # Windows consoles / redirected output may not encode arrows and dashes.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(
        description="Enhance image, then convert to SVG and EPS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("image", help="Input image path")
    parser.add_argument("--output-dir", "-o", default="output", help="Output directory (default: output)")
    parser.add_argument("--no-enhance", action="store_true", help="Skip enhancement step entirely")
    parser.add_argument(
        "--call-agent", action=argparse.BooleanOptionalAction, default=None,
        help="Use gpt-image-1 for enhancement (overrides CALL_AGENT env)",
    )
    parser.add_argument(
        "--use-vtracer", action=argparse.BooleanOptionalAction, default=None,
        help="Use vtracer for PNG→SVG instead of Inkscape (overrides USE_VTRACER env)",
    )
    parser.add_argument(
        "--use-vtracer-agent", action=argparse.BooleanOptionalAction, default=None,
        help="After vtracer trace, run GPT-4o vision agent to optimize params (overrides USE_VTRACER_AGENT env)",
    )
    parser.add_argument(
        "--use-realesrgan", action=argparse.BooleanOptionalAction, default=None,
        help="Run Real-ESRGAN AI upscale after PIL upscale (overrides USE_REALESRGAN env)",
    )
    parser.add_argument(
        "--realesrgan-tile", type=int, default=None,
        help="Real-ESRGAN tile size (overrides REALESRGAN_TILE env, default: 512)",
    )
    parser.add_argument(
        "--remove-bg", action=argparse.BooleanOptionalAction, default=None,
        help="Remove background before tracing (overrides REMOVE_BG env)",
    )
    parser.add_argument(
        "--use-sam2", action=argparse.BooleanOptionalAction, default=None,
        help="Legacy name for layered mode — now runs the smart engine (overrides USE_SAM2 env)",
    )
    parser.add_argument(
        "--engine", choices=["smart", "inkscape", "vtracer"], default=None,
        help="Tracing engine (overrides VECTOR_ENGINE env and the legacy flags)",
    )
    parser.add_argument(
        "--verify", action=argparse.BooleanOptionalAction, default=None,
        help="Quality checks + repair loop (overrides VERIFY env, default on)",
    )
    parser.add_argument(
        "--repair-rounds", type=int, default=None,
        help="Max repair rounds of the smart engine (overrides REPAIR_ROUNDS env, default 2)",
    )
    parser.add_argument(
        "--vlm-review", action=argparse.BooleanOptionalAction, default=None,
        help="Let a vision model review the result and report located defects (overrides VLM_REVIEW env)",
    )
    parser.add_argument(
        "--feature-scale", action=argparse.BooleanOptionalAction, default=None,
        help="Upscale further when strokes / letter counters are tiny (overrides FEATURE_SCALE env, default on)",
    )
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: File not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    if img_path.suffix.lower() not in SUPPORTED_FORMATS:
        print(
            f"Error: Unsupported format '{img_path.suffix}'.\n"
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}",
            file=sys.stderr,
        )
        sys.exit(1)

    out_dir = Path(args.output_dir)
    esrgan_tile = args.realesrgan_tile if args.realesrgan_tile is not None else int(os.getenv("REALESRGAN_TILE", "512"))

    # Engine: --engine > legacy CLI flag > VECTOR_ENGINE env > legacy env flags > default.
    engine = args.engine
    if engine is None and args.use_vtracer is None and args.use_sam2 is None:
        engine = os.getenv("VECTOR_ENGINE") or None
    repair_rounds = args.repair_rounds if args.repair_rounds is not None else int(os.getenv("REPAIR_ROUNDS", "2"))

    cfg = PipelineConfig(
        call_agent        = _resolve(args.call_agent,        "CALL_AGENT",        False),
        use_vtracer       = _resolve(args.use_vtracer,       "USE_VTRACER",       False),
        use_vtracer_agent = _resolve(args.use_vtracer_agent, "USE_VTRACER_AGENT", False),
        use_esrgan        = _resolve(args.use_realesrgan,    "USE_REALESRGAN",    False),
        esrgan_tile       = esrgan_tile,
        remove_bg         = _resolve(args.remove_bg,         "REMOVE_BG",         False),
        use_sam2          = _resolve(args.use_sam2,          "USE_SAM2",          False),
        no_enhance        = args.no_enhance,
        engine            = engine,
        verify            = _resolve(args.verify,            "VERIFY",            True),
        repair_rounds     = repair_rounds,
        vlm_review        = _resolve(args.vlm_review,        "VLM_REVIEW",        False),
        feature_scale     = _resolve(args.feature_scale,     "FEATURE_SCALE",     True),
    )

    result = run_pipeline(img_path, out_dir, cfg)
    if result.get("report"):
        print(f"\nQuality report: {result['report']}")

    from pipeline.token_tracker import tracker
    tracker.summary()
    print(f"\nDone! Files written to {out_dir}/")


if __name__ == "__main__":
    main()
