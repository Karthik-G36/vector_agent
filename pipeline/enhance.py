"""
Prepare a raster for vector tracing.

Default mode (no API calls):
  1. Colour-manage to sRGB (ICC-aware, CMYK-safe) and keep real transparency.
  2. Resize to the working resolution: small images are upscaled so curves fit
     smoothly, very large images are capped (see pipeline.imaging.working_scale).
     Pillow premultiplies alpha internally when resizing RGBA, so transparent
     pixels do not bleed dark fringes into the edges.
  3. Edge-preserving bilateral filter: flattens JPEG blocks and noise inside
     colour regions while keeping step edges sharp. This replaces the old
     UnsharpMask (which created halo rings that the tracer turned into extra
     colour bands) + Gaussian blur (which then smeared those halos).
  4. Alpha is thresholded to a crisp binary cutout (vectors have no partial
     coverage).

Agent mode (CALL_AGENT=true): gpt-image-1 enhancement first, then the result is
resized back to the source aspect ratio and run through the same steps 3–4.
Note: gpt-image-1 is generative and may alter text or shapes.
"""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from pipeline.imaging import (
    ALPHA_THRESHOLD,
    has_transparency,
    scaled_size,
    to_srgb,
    working_scale,
)
from pipeline.token_tracker import tracker

# Bilateral filter: d = neighbourhood diameter; sigmaColor = how different two
# colours may be and still be averaged; sigmaSpace = spatial falloff.
_BILATERAL_D = 7
_BILATERAL_SIGMA_COLOR = 35
_BILATERAL_SIGMA_SPACE = 35

# gpt-image-1 supported output sizes (width x height)
_GPT_SIZES = [
    (1024, 1024),
    (1536, 1024),  # landscape
    (1024, 1536),  # portrait
]

_GPT_PROMPT = (
    "Image enhancement task only. "
    "Text integrity is highest priority. "
    "Preserve the original image composition exactly. "
    "Do not redesign, recreate, reinterpret, restyle, or modify any visual element. "
    "Maintain exact layout, positioning, spacing, proportions, colors, gradients, shadows, and background. "
    "Preserve all text exactly as present in the source image, including every character, glyph, font appearance, alignment, and spacing. "
    "Do not replace, correct, or redraw text. "
    "If enhancement would alter text, preserve original text appearance unchanged. "
    "Only improve clarity, denoising, sharpness, and resolution."
)


def _smooth_and_finalize(img: Image.Image) -> Image.Image:
    """Bilateral-filter the colour channels and binarize alpha (if any)."""
    if img.mode == "RGBA":
        arr = np.array(img)
        rgb = np.ascontiguousarray(arr[:, :, :3])
        alpha = arr[:, :, 3]
        smoothed = cv2.bilateralFilter(rgb, _BILATERAL_D, _BILATERAL_SIGMA_COLOR, _BILATERAL_SIGMA_SPACE)
        crisp_alpha = np.where(alpha >= ALPHA_THRESHOLD, 255, 0).astype(np.uint8)
        return Image.fromarray(np.dstack([smoothed, crisp_alpha]))

    arr = np.array(img.convert("RGB"))
    smoothed = cv2.bilateralFilter(arr, _BILATERAL_D, _BILATERAL_SIGMA_COLOR, _BILATERAL_SIGMA_SPACE)
    return Image.fromarray(smoothed)


def enhance_image(input_path: str, output_path: str) -> None:
    """Colour-manage, resize to working resolution, edge-preserving smooth."""
    with Image.open(input_path) as raw:
        orig_w, orig_h = raw.size
        img = to_srgb(raw)

    target_w, target_h = scaled_size(orig_w, orig_h, working_scale(orig_w, orig_h))
    if (target_w, target_h) != (orig_w, orig_h):
        img = img.resize((target_w, target_h), Image.LANCZOS)

    result = _smooth_and_finalize(img)
    result.save(output_path, format="PNG")

    alpha_note = " (alpha preserved)" if result.mode == "RGBA" else ""
    print(f"      {orig_w}x{orig_h} -> {target_w}x{target_h} (LANCZOS + bilateral){alpha_note}")


def _pick_gpt_size(w: int, h: int) -> str:
    ratio = w / h
    best = min(_GPT_SIZES, key=lambda s: abs((s[0] / s[1]) - ratio))
    return f"{best[0]}x{best[1]}"


def enhance_with_agent(input_path: str, output_path: str) -> None:
    """
    Enhance via gpt-image-1, then restore the SOURCE aspect ratio and working
    resolution, re-attach the source alpha, and apply the bilateral filter.
    """
    with Image.open(input_path) as raw:
        orig_w, orig_h = raw.size
        source = to_srgb(raw)

    size = _pick_gpt_size(orig_w, orig_h)
    print(f"      [gpt-image-1] {orig_w}x{orig_h} -> requesting {size} ...")

    buf = io.BytesIO()
    source.save(buf, format="PNG")

    from openai import OpenAI
    client = OpenAI()
    response = client.images.edit(
        model="gpt-image-1",
        image=("image.png", buf.getvalue(), "image/png"),
        prompt=_GPT_PROMPT,
        size=size,
    )

    usage = getattr(response, "usage", None)
    if usage:
        tracker.record(
            label="gpt-image-1 (enhance)",
            model="gpt-image-1",
            prompt_tokens=getattr(usage, "input_tokens", 0),
            completion_tokens=getattr(usage, "output_tokens", 0),
            total_tokens=getattr(usage, "total_tokens", 0),
        )

    raw_bytes = base64.b64decode(response.data[0].b64_json)
    target_w, target_h = scaled_size(orig_w, orig_h, working_scale(orig_w, orig_h))

    with Image.open(io.BytesIO(raw_bytes)) as gpt_img:
        # gpt-image-1 only returns 3 fixed sizes — resize back to the source
        # aspect ratio so the output is not stretched.
        enhanced = gpt_img.convert("RGB").resize((target_w, target_h), Image.LANCZOS)

    if has_transparency(source):
        alpha = source.getchannel("A").resize((target_w, target_h), Image.LANCZOS)
        enhanced = enhanced.convert("RGBA")
        enhanced.putalpha(alpha)

    _smooth_and_finalize(enhanced).save(output_path, format="PNG")
    print(f"      [gpt-image-1] done: {orig_w}x{orig_h} -> {target_w}x{target_h} (aspect restored + bilateral)")
