"""Colour segmentation for layered mode: palette label map -> stacked masks.

Uses the perceptual palette from pipeline.palette (flat-pixel estimation,
anti-alias/halo colours dissolved, edges smoothed), then writes one mask per
palette colour for Potrace.

Masks are STACKED (cumulative): colours are painted largest-area first, and the
mask for layer i covers its own pixels PLUS every pixel of the layers painted
above it. Each layer therefore extends underneath its neighbours, so adjacent
colours overlap instead of meeting edge-to-edge — no hairline background seams
from independently traced boundaries, and every boundary is defined by exactly
one traced edge (the upper layer's).

Masks use the Potrace convention: black = region to trace.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.palette import Palette, analyze_image


def segment_image(input_path: str, output_dir: str, palette: Palette | None = None,
                  upscale: float = 1.0) -> list[dict]:
    """
    Returns [{"mask_path": str, "color": (r, g, b)}, ...] bottom layer first.
    Transparent pixels are in no mask, so a transparent background stays
    transparent.
    """
    pal = palette if palette is not None else analyze_image(input_path, upscale)
    labels = pal.labels
    h, w = labels.shape
    out_dir = Path(output_dir)

    results = []
    for i, color in enumerate(pal.colors_rgb):
        stacked = labels >= i          # this colour + all colours painted above it
        if not stacked.any():
            continue
        mask_path = out_dir / f"mask_{i:03d}.png"
        Image.fromarray(np.where(stacked, 0, 255).astype(np.uint8)).save(str(mask_path))
        color_t = tuple(int(c) for c in color)
        results.append({"mask_path": str(mask_path), "color": color_t})
        print(f"      layer {i}: rgb{color_t}, own area={int((labels == i).sum()):,}")

    if not results:
        raise ValueError("Colour segmentation produced no layers.")
    print(f"      {len(results)} stacked colour layers from {w}x{h} image")
    return results


def merge_masks_by_color(segments: list[dict], _output_dir) -> list[dict]:
    """Pass-through kept for API compatibility: masks are already one per colour."""
    return segments
