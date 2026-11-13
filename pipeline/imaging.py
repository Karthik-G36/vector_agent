"""
Shared raster helpers: colour management, transparency detection, working-size math.

Every stage that opens an image should go through to_srgb() so that:
  - embedded ICC profiles (including CMYK and greyscale profiles) are applied
    to the ORIGINAL pixel data before any mode conversion, and
  - the alpha channel survives whenever the image is actually transparent.
"""
from __future__ import annotations

import io

from PIL import Image, ImageCms

# Working resolution for tracing. Small inputs are upscaled so curves fit
# smoothly; very large inputs are capped to keep tracing time bounded.
TARGET_MIN_LONG_SIDE = 1200
MAX_WORKING_LONG_SIDE = 2400
MAX_UPSCALE = 4.0

# Alpha values at or above this are treated as opaque when a binary
# decision is needed (vector shapes have no partial coverage).
ALPHA_THRESHOLD = 128

_ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")


def _alpha_channel(img: Image.Image) -> Image.Image | None:
    if img.mode in _ALPHA_MODES or (img.mode == "P" and "transparency" in img.info):
        return img.convert("RGBA").getchannel("A")
    return None


def has_transparency(img: Image.Image) -> bool:
    """True only if the image has an alpha channel with at least one non-opaque pixel."""
    alpha = _alpha_channel(img)
    return alpha is not None and alpha.getextrema()[0] < 255


def to_srgb(img: Image.Image) -> Image.Image:
    """
    Return an sRGB image: mode "RGBA" if the source is actually transparent,
    otherwise mode "RGB".

    The ICC profile is applied to the source pixels in their native colour
    space (CMYK, L, RGB). Converting to RGB first and then applying a CMYK
    profile fails silently and produces wrong colours (e.g. olive green
    rendered as neon green).
    """
    alpha = _alpha_channel(img)
    if alpha is not None and alpha.getextrema()[0] == 255:
        alpha = None  # alpha channel present but fully opaque — drop it

    rgb: Image.Image | None = None
    icc_bytes = img.info.get("icc_profile")
    if icc_bytes:
        try:
            base = img
            if img.mode in ("RGBA", "RGBa", "P", "PA"):
                base = img.convert("RGB")
            elif img.mode in ("LA", "La"):
                base = img.convert("L")
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            srgb_profile = ImageCms.createProfile("sRGB")
            rgb = ImageCms.profileToProfile(base, src_profile, srgb_profile, outputMode="RGB")
        except Exception:
            rgb = None

    if rgb is None:
        rgb = img.convert("RGB")

    if alpha is not None:
        rgb = rgb.convert("RGBA")
        rgb.putalpha(alpha)
    return rgb


def working_scale(w: int, h: int) -> float:
    """
    Scale factor that brings the long side into
    [TARGET_MIN_LONG_SIDE, MAX_WORKING_LONG_SIDE], capped at MAX_UPSCALE.
    """
    long_side = max(w, h)
    if long_side <= 0:
        return 1.0
    if long_side < TARGET_MIN_LONG_SIDE:
        return min(MAX_UPSCALE, TARGET_MIN_LONG_SIDE / long_side)
    if long_side > MAX_WORKING_LONG_SIDE:
        return MAX_WORKING_LONG_SIDE / long_side
    return 1.0


def upscale_image_file(src: str, dst: str, factor: float) -> tuple[int, int]:
    """
    Resample the working image by `factor` (LANCZOS). Alpha is resampled
    separately and re-binarized, so edges stay crisp and transparency is kept.
    Returns the new size.
    """
    with Image.open(src) as img:
        img.load()
        size = scaled_size(img.width, img.height, factor)
        transparent = has_transparency(img)
        rgb = img.convert("RGB").resize(size, Image.LANCZOS)
        if transparent:
            alpha = img.convert("RGBA").getchannel("A").resize(size, Image.LANCZOS)
            alpha = alpha.point(lambda a: 255 if a >= ALPHA_THRESHOLD else 0)
            rgb = rgb.convert("RGBA")
            rgb.putalpha(alpha)
    rgb.save(dst)
    return size


def scaled_size(w: int, h: int, scale: float) -> tuple[int, int]:
    return max(1, round(w * scale)), max(1, round(h * scale))


def image_size(path: str) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


def file_has_transparency(path: str) -> bool:
    with Image.open(path) as img:
        return has_transparency(img)
