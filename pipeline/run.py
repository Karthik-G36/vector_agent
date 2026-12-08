"""
Core pipeline orchestration — callable from CLI (main.py) and API (api/worker.py).

  1. Enhance        working-size resize + bilateral filter (or Real-ESRGAN / gpt-image-1)
  2. Remove bg      optional (rembg)
  3. Analyse        palette (halo-free colours), feature-size upscale so the thinnest
                    strokes and smallest holes survive, text detection (OCR)
  4. Plan           choose the engine: smart (region-based, self-checking) for flat-colour
                    art; Inkscape for photos / gradients; or the engine the caller asked for
  5. Trace          smart: primitives + Potrace per stacked colour layer, detail regions,
                    verify-and-repair loop.  inkscape / vtracer: traced from the cleaned image,
                    then verified (report only)
  6. Finish         minify, original width/height, EPS, JSON quality report
"""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.enhance import enhance_image
from pipeline.imaging import file_has_transparency, image_size, upscale_image_file
from pipeline.palette import Palette, analyze_image, write_snapped
from pipeline.svg_utils import (apply_alpha_clip, count_vector_shapes, minify_svg,
                                normalize_svg_dimensions, remap_fills)
from pipeline.vectorize import VectorizationError, potrace_available, svg_to_eps

ENGINES = ("smart", "inkscape", "vtracer")


@dataclass
class PipelineConfig:
    call_agent: bool = False
    use_vtracer: bool = False
    use_vtracer_agent: bool = False
    use_esrgan: bool = False
    esrgan_tile: int = 512
    remove_bg: bool = False
    use_sam2: bool = False           # legacy name for layered mode -> smart engine
    no_enhance: bool = False
    engine: str | None = None        # smart | inkscape | vtracer (None: from flags / default)
    verify: bool = True              # quality checks; drive the repair loop in the smart engine
    repair_rounds: int = 2
    vlm_review: bool = False         # vision-model review inside the smart engine's loop
    feature_scale: bool = True       # upscale further when strokes / holes are tiny


def resolve_engine(cfg: PipelineConfig) -> str:
    """Explicit engine > legacy flags (use_vtracer, use_sam2) > smart (if Potrace) > inkscape."""
    if cfg.engine:
        engine = cfg.engine.strip().lower()
        if engine == "layered":
            engine = "smart"
        if engine not in ENGINES:
            raise ValueError(f"Unknown engine '{cfg.engine}'. Choose one of: {', '.join(ENGINES)}")
        return engine
    if cfg.use_vtracer:
        return "vtracer"
    if cfg.use_sam2:
        return "smart"
    return "smart" if potrace_available() else "inkscape"


def _write_alpha_mask(palette: Palette, mask_path: Path) -> None:
    """Binary mask in Potrace convention: black = opaque (keep), white = transparent.
    Built from the smoothed label map so it matches the traced colour edges."""
    Image.fromarray(np.where(palette.labels >= 0, 0, 255).astype(np.uint8)).save(mask_path)


def _inkscape_scans(palette: Palette, transparent: bool) -> int:
    """Number of distinct colours in the white-flattened snapped image."""
    has_white = any(tuple(int(v) for v in c) == (255, 255, 255) for c in palette.colors_rgb)
    return len(palette.colors_rgb) + (1 if transparent and not has_white else 0)


def run_pipeline(img_path: Path, out_dir: Path, cfg: PipelineConfig) -> dict:
    """
    Run the full vectorization pipeline.
    Returns {"svg", "eps", "tracer", "report", "quality"}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem
    orig_w, orig_h = image_size(str(img_path))
    engine = resolve_engine(cfg)

    total_steps = (5 + (1 if cfg.use_esrgan and not cfg.no_enhance else 0) + (1 if cfg.remove_bg else 0))
    step = 0

    print(f"\n=== Vector Agent ===")
    print(f"Input : {img_path} ({orig_w}x{orig_h})")
    print(f"Output: {out_dir}/")
    print(f"Engine: {engine}")

    def next_step(label: str) -> None:
        nonlocal step
        step += 1
        print(f"\n[{step}/{total_steps}] {label}")

    # ── 1. Enhance ────────────────────────────────────────────────────────────
    if cfg.no_enhance:
        source_png = img_path
        if cfg.use_esrgan:
            print("\n[warn] --use-realesrgan ignored because --no-enhance is set")
        next_step("Enhancement skipped (--no-enhance)")
    else:
        enhanced_png = out_dir / f"{stem}_enhanced.png"
        if cfg.use_esrgan:
            next_step("Upscaling with Real-ESRGAN (priority step)...")
            from pipeline.upscale import upscale_image
            shutil.copy2(str(img_path), str(enhanced_png))
            upscale_image(str(enhanced_png), tile=cfg.esrgan_tile)
            source_png = enhanced_png
            if cfg.call_agent:
                next_step("Enhancing Real-ESRGAN output with gpt-image-1...")
                from pipeline.enhance import enhance_with_agent
                enhance_with_agent(str(enhanced_png), str(enhanced_png))
            else:
                next_step("Preparing Real-ESRGAN output (resize + bilateral)...")
                enhance_image(str(enhanced_png), str(enhanced_png))
        elif cfg.call_agent:
            next_step("Enhancing with gpt-image-1 + resize + bilateral...")
            from pipeline.enhance import enhance_with_agent
            enhance_with_agent(str(img_path), str(enhanced_png))
            source_png = enhanced_png
        else:
            next_step("Enhancing (resize to working size + bilateral)...")
            enhance_image(str(img_path), str(enhanced_png))
            source_png = enhanced_png
        print(f"      Saved: {enhanced_png.name}")

    # ── 2. Remove background (optional) ──────────────────────────────────────
    if cfg.remove_bg:
        nobg_png = out_dir / f"{stem}_nobg.png"
        next_step("Removing background (rembg)...")
        from pipeline.removebg import remove_background
        remove_background(str(source_png), str(nobg_png))
        print(f"      Saved: {nobg_png.name}")
        source_png = nobg_png

    # ── 3. Analyse: palette, feature size, text ──────────────────────────────
    next_step("Analysing colours, feature sizes and text...")
    transparent = file_has_transparency(str(source_png))
    if transparent:
        print("      Source has transparency — background will stay transparent")
    work_w, work_h = image_size(str(source_png))
    palette = analyze_image(str(source_png), upscale=work_w / orig_w)
    print(f"      Palette: {palette.describe()}")

    scale_info: dict = {"factor": 1.0}
    if cfg.feature_scale and palette.is_flat_art:
        from pipeline.regions import feature_scale
        factor, scale_info = feature_scale(palette.labels, current_upscale=work_w / orig_w)
        scale_info["factor"] = round(factor, 3)
        if factor > 1.0:
            work_png = out_dir / f"{stem}_work.png"
            work_w, work_h = upscale_image_file(str(source_png), str(work_png), factor)
            source_png = work_png
            palette = analyze_image(str(source_png), upscale=work_w / orig_w)
            print(f"      Fine detail (thinnest stroke/hole {scale_info.get('thinnest_px')} px): "
                  f"working image upscaled x{factor:.2f} -> {work_w}x{work_h}")

    text_boxes = []
    text_analysis = {"status": "not_run", "reason": "text detection runs for flat artwork"}
    if palette.is_flat_art and (engine == "smart" or cfg.verify):
        from pipeline import textdetect
        if textdetect.available():
            with Image.open(source_png) as im:
                text_boxes = textdetect.detect_text(np.asarray(im.convert("RGB")))
            text_analysis = {"status": "detected" if text_boxes else "no_confident_text",
                             "boxes_detected": len(text_boxes), "ocr": "Tesseract available"}
            if not text_boxes:
                text_analysis["reason"] = "No words passed the OCR confidence and length filters"
            if text_boxes:
                from pipeline.palette import unify_text_colours
                palette.labels = unify_text_colours(palette.labels, palette.colors_lab,
                                                    [b.bbox for b in text_boxes])
                words = " ".join(b.text for b in text_boxes[:12])
                print(f"      Text: {len(text_boxes)} word(s) — {words}{' ...' if len(text_boxes) > 12 else ''}")
        else:
            text_analysis = {"status": "unavailable", "boxes_detected": 0,
                             "reason": textdetect.unavailable_reason}
            print(f"      Text: OCR not available — {textdetect.unavailable_reason}")

    # ── 4. Plan ───────────────────────────────────────────────────────────────
    if engine == "smart" and not palette.is_flat_art:
        print("      Plan: continuous-tone image (photo / gradient) — a flat-colour vector would "
              "posterize it; using the Inkscape engine instead")
        engine = "inkscape"
    if engine == "smart" and not potrace_available():
        print("      Plan: Potrace CLI not found — the smart engine falls back to OpenCV polygon tracing")

    # ── 5. Trace ──────────────────────────────────────────────────────────────
    svg_path = out_dir / f"{stem}.svg"
    report = None
    fringe: dict = {}
    rounds: list = []
    details: list = []
    flat_png: Path | None = out_dir / f"{stem}_flat.png" if palette.is_flat_art else None

    if engine == "smart":
        next_step("Tracing (smart engine: primitives + Potrace, verify and repair)...")
        from pipeline import smart
        inp = smart.SmartInput(str(source_png), palette, work_w / orig_w, transparent, text_boxes)
        with tempfile.TemporaryDirectory() as tmp:
            result = smart.run(inp, str(svg_path), verify=cfg.verify, max_rounds=max(0, cfg.repair_rounds),
                               vlm_review=cfg.vlm_review, render_png=str(Path(tmp) / "render.png"))
        report, rounds, details = result.report, result.rounds, [d.as_dict() for d in result.details]
        tracer_used = "smart"
    else:
        next_step(f"Tracing PNG to SVG via {engine}...")
        vtracer_ok = False
        if engine == "vtracer":
            try:
                from pipeline.vtracer_convert import png_to_svg as vtracer_png_to_svg
                if flat_png:
                    write_snapped(palette, str(flat_png))  # keeps alpha; vtracer skips transparent px
                vtracer_png_to_svg(str(flat_png or source_png), str(svg_path))
                vtracer_ok = True
                tracer_used = "vtracer"
            except Exception as e:
                print(f"      [vtracer] failed: {e}")
                print(f"      [vtracer] falling back to Inkscape...")

        if not vtracer_ok:
            from pipeline.vectorize import png_to_svg as inkscape_png_to_svg
            if flat_png:
                write_snapped(palette, str(flat_png), flatten_on_white=True)
                inkscape_png_to_svg(str(flat_png), str(svg_path), scans=_inkscape_scans(palette, transparent))
                remap_fills(str(svg_path), palette.colors_rgb)
            else:
                inkscape_png_to_svg(str(source_png), str(svg_path))
            tracer_used = "Inkscape (vtracer fallback)" if engine == "vtracer" else "Inkscape"

        if engine == "vtracer" and cfg.use_vtracer_agent:
            if vtracer_ok:
                print("      Optimizing vtracer params with vision agent...")
                from pipeline.vtracer_agent import optimize
                from pipeline.vtracer_convert import DEFAULT_PARAMS
                optimize(str(source_png), str(svg_path), DEFAULT_PARAMS,
                         trace_png=str(flat_png) if flat_png else None)
            else:
                print("      [vtracer-agent] skipped — vtracer failed, keeping Inkscape result")

        if transparent and not vtracer_ok:
            # Inkscape cannot trace alpha; clip the result back to the alpha mask.
            with tempfile.TemporaryDirectory() as tmp:
                mask_png = Path(tmp) / "alpha_mask.png"
                _write_alpha_mask(palette, mask_png)
                apply_alpha_clip(str(svg_path), str(mask_png))
            print("      Clipped to alpha mask (transparent background preserved)")

        if cfg.verify and palette.is_flat_art:
            from pipeline import quality
            with Image.open(source_png) as im:
                source_rgb = np.asarray(im.convert("RGB"))
            report = quality.evaluate(str(svg_path), palette.labels, palette.colors_lab,
                                      source_rgb=source_rgb, text_boxes=text_boxes, source_px=work_w / orig_w,
                                      gradients=palette.gradients)
            print(f"      Quality: {report.summary()}")
            if report.repairable():
                print("      (the smart engine repairs such issues automatically: --engine smart)")
        elif cfg.verify and transparent:
            from pipeline import quality
            fringe = quality.measure_edge_fringe(str(svg_path), str(source_png), work_w / orig_w)
            if fringe:
                print(f"      Edge fringe: {fringe['edge_fringe_pct']:.1f}% of edge pixels off-colour "
                      f"(mean dE {fringe['edge_fringe_de']:.1f})")

    # ── 6. Finish ─────────────────────────────────────────────────────────────
    before, after = minify_svg(str(svg_path))
    print(f"      Minified SVG: {before // 1024} KB -> {after // 1024} KB")
    svg_text = svg_path.read_text(encoding="utf-8")
    if "<image" in svg_text or count_vector_shapes(svg_text) == 0:
        raise VectorizationError(f"{tracer_used} output contains no vector geometry.")

    # Output renders at the ORIGINAL image size; traced coordinates live in the viewBox.
    normalize_svg_dimensions(str(svg_path), orig_w, orig_h)
    print(f"      Saved: {svg_path.name} ({orig_w}x{orig_h}, {count_vector_shapes(svg_text)} shapes)")

    eps_path = out_dir / f"{stem}.eps"
    next_step("Converting SVG to EPS via Inkscape...")
    svg_to_eps(str(svg_path), str(eps_path))
    print(f"      Saved: {eps_path.name}")

    report_path = out_dir / f"{stem}_report.json"
    report_data = {
        "input": {"file": img_path.name, "width": orig_w, "height": orig_h},
        "engine": tracer_used,
        "working_size": [work_w, work_h],
        "feature_scale": scale_info,
        "palette": {"colors": ["#{:02x}{:02x}{:02x}".format(*c) for c in palette.colors_rgb],
                    "flat_art": palette.is_flat_art, "transparent": transparent},
        "text": [b.as_dict() for b in text_boxes],
        "text_analysis": text_analysis,
        "detail_regions": details,
        "rounds": rounds,
        "quality": report.as_dict() if report else None,
    }
    if fringe:
        report_data["edge_fringe"] = fringe
    report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    if report:
        print(f"\n      Final quality: {report.summary()}")

    return {
        "svg": str(svg_path),
        "eps": str(eps_path),
        "tracer": tracer_used,
        "report": str(report_path),
        "quality": {"score": round(report.score, 2), "summary": report.summary(),
                    "issues": len(report.issues)} if report else None,
    }
