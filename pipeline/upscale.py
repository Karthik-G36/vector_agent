"""
Real-ESRGAN upscaling step (optional).

Overwrites the input file in-place with a 4x upscaled version.
Only imported when USE_REALESRGAN=true — torch never loads otherwise.

Transparency: Real-ESRGAN only processes RGB, so the alpha channel is
upscaled separately (bicubic) and re-attached.

Requires: torch, torchvision, opencv-python, realesrgan, basicsr
"""

# Torchvision compatibility patch — must run before any basicsr/realesrgan import.
# Newer torchvision removed functional_tensor but basicsr still imports from it.
import sys
import types

try:
    from torchvision.transforms.functional import rgb_to_grayscale as _rgb2gray
    _compat = types.ModuleType("torchvision.transforms.functional_tensor")
    _compat.rgb_to_grayscale = _rgb2gray
    sys.modules["torchvision.transforms.functional_tensor"] = _compat
except Exception:
    pass

import threading

import cv2
import numpy as np
from PIL import Image
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

from pipeline.imaging import to_srgb

_MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/"
    "download/v0.1.0/RealESRGAN_x4plus.pth"
)

# One upsampler per tile size; the lock makes lazy loading and inference safe
# when several API worker threads run jobs concurrently.
_upsamplers: dict[int, RealESRGANer] = {}
_lock = threading.Lock()


def _get_upsampler(tile: int) -> RealESRGANer:
    upsampler = _upsamplers.get(tile)
    if upsampler is None:
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4,
        )
        upsampler = RealESRGANer(
            scale=4,
            model_path=_MODEL_URL,
            model=model,
            tile=tile,
            tile_pad=10,
            pre_pad=0,
            half=False,
        )
        _upsamplers[tile] = upsampler
    return upsampler


def upscale_image(image_path: str, tile: int = 512) -> None:
    """
    Upscale image at image_path 4x with Real-ESRGAN and overwrite it in-place.
    tile=512 is safe for CPU and low-VRAM GPU; use tile=0 for full-image on high-VRAM GPU.
    """
    with Image.open(image_path) as raw:
        orig_w, orig_h = raw.size
        img = to_srgb(raw)

    alpha = np.array(img.getchannel("A")) if img.mode == "RGBA" else None
    img_bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    with _lock:
        output_bgr, _ = _get_upsampler(tile).enhance(img_bgr, outscale=4)

    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    out_h, out_w = output_rgb.shape[:2]

    if alpha is not None:
        alpha_up = cv2.resize(alpha, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        out_img = Image.fromarray(np.dstack([output_rgb, alpha_up]))
    else:
        out_img = Image.fromarray(output_rgb)

    out_img.save(image_path, format="PNG")
    print(f"      Real-ESRGAN: {orig_w}x{orig_h} -> {out_w}x{out_h}")
