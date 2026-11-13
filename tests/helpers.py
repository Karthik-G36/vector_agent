"""Shared helpers for the test-suite: synthetic artwork with known geometry."""
from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NAVY, WHITE, GREY, YELLOW = (43, 41, 105), (254, 254, 255), (67, 67, 68), (254, 176, 20)
SUPERSAMPLE = 4


def antialiased(draw_fn, size, background, ss: int = SUPERSAMPLE) -> Image.Image:
    """Draw at ss x resolution and downsample -> realistic anti-aliased edges."""
    big = Image.new("RGBA", (size[0] * ss, size[1] * ss), background)
    draw_fn(ImageDraw.Draw(big), ss)
    return big.resize(size, Image.LANCZOS)


def jpeg(img: Image.Image, quality: int = 75) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def binary_shape(draw_fn, size=(160, 160), ss: int = 8) -> np.ndarray:
    """Boolean mask of a shape drawn at ss x and box-downsampled (50 % coverage)."""
    big = Image.new("L", (size[0] * ss, size[1] * ss), 0)
    draw_fn(ImageDraw.Draw(big), ss)
    return np.asarray(big.resize(size, Image.BOX), np.float32) / 255.0 >= 0.5


def has_inkscape() -> bool:
    try:
        from pipeline.vectorize import _inkscape
        _inkscape()
        return True
    except Exception:
        return False


def has_potrace() -> bool:
    return shutil.which("potrace") is not None


def synthetic_logo(path: Path) -> None:
    """
    Navy text-like glyphs (with counters) and a ring on white, an unrelated
    grey bar and a yellow bar — JPEG compressed, so edges carry halo pixels.
    """
    def draw(d, s):
        d.rectangle([0, 0, 480 * s, 8 * s], fill=YELLOW)
        d.rectangle([0, 270 * s, 200 * s, 280 * s], fill=GREY)
        # 'o'-like glyphs: discs with holes (counters)
        for i, x in enumerate((30, 110, 190)):
            d.ellipse([x * s, 60 * s, (x + 60) * s, 120 * s], fill=NAVY)
            d.ellipse([(x + 18) * s, 78 * s, (x + 42) * s, 102 * s], fill=WHITE)
        # an 'E' (polygon) and a ring (circle with hole)
        d.polygon([(280 * s, 50 * s), (340 * s, 50 * s), (340 * s, 64 * s), (296 * s, 64 * s), (296 * s, 84 * s),
                   (330 * s, 84 * s), (330 * s, 98 * s), (296 * s, 98 * s), (296 * s, 116 * s), (342 * s, 116 * s),
                   (342 * s, 130 * s), (280 * s, 130 * s)], fill=NAVY)
        d.ellipse([370 * s, 150 * s, 460 * s, 240 * s], fill=NAVY)
        d.ellipse([392 * s, 172 * s, 438 * s, 218 * s], fill=WHITE)
        # small text-like strokes with a narrow counter ('e'-like slit)
        for x in range(40, 250, 30):
            d.rectangle([x * s, 170 * s, (x + 16) * s, 200 * s], fill=NAVY)
            d.rectangle([(x + 4) * s, 182 * s, (x + 12) * s, 186 * s], fill=WHITE)
    jpeg(antialiased(draw, (480, 300), WHITE + (255,)), 80).save(path)
