"""
Convert PNG → SVG and SVG → EPS using Inkscape.

Pre-processing before trace:
  - Noise/JPEG-block smoothing happens in the enhance step (edge-preserving
    bilateral filter). No blur here: blurring smears edges into intermediate
    colours that the tracer turns into concentric ring layers.
  - Flat-colour art arrives palette-snapped (pipeline.palette) and is traced
    with one scan per colour and Inkscape's own smoothing off; other images
    are quantized to 16 colours here.
  - Transparent pixels are composited onto white for Inkscape (which cannot
    trace alpha); the caller clips the result back to the alpha mask. First
    the shape's edge colours are bled outward (_bleed_edges), so no blend of
    shape colour and white exists inside the clip to be traced as a ring.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


class VectorizationError(RuntimeError):
    """Raised when a tracer produces no usable vector geometry."""


# ── Inkscape discovery ─────────────────────────────────────────────────────────

_INKSCAPE_CANDIDATES = [
    # Windows - latest versions
    r"C:\Program Files\Inkscape\bin\inkscape.exe",
    r"C:\Program Files\Inkscape\inkscape.exe",
    r"C:\Program Files (x86)\Inkscape\bin\inkscape.exe",
    r"C:\Program Files (x86)\Inkscape\inkscape.exe",

    # Windows - user/local installs
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Inkscape\bin\inkscape.exe"),
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Inkscape\inkscape.exe"),
    os.path.expandvars(r"%APPDATA%\Inkscape\bin\inkscape.exe"),

    # Chocolatey
    r"C:\ProgramData\chocolatey\bin\inkscape.exe",

    # Scoop
    os.path.expandvars(r"%USERPROFILE%\scoop\apps\inkscape\current\bin\inkscape.exe"),

    # Winget/MS Store related
    os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Inkscape.Inkscape_*"
    ),

    # Linux
    "/usr/bin/inkscape",
    "/usr/local/bin/inkscape",
    "/snap/bin/inkscape",
    "/var/lib/flatpak/exports/bin/org.inkscape.Inkscape",

    # macOS
    "/Applications/Inkscape.app/Contents/MacOS/inkscape",
    "/Applications/Inkscape.app/Contents/Resources/bin/inkscape",
    "/opt/homebrew/bin/inkscape",
    "/usr/local/bin/inkscape",

    # Fallback (PATH lookup)
    "inkscape",
]

def _inkscape() -> str:
    for c in _INKSCAPE_CANDIDATES:
        p = Path(c)
        if p.is_file():
            return str(p)
        if shutil.which(c):
            return c
    raise RuntimeError(
        "Inkscape not found.\n"
        "Install from https://inkscape.org/release/ then restart your terminal."
    )


def _run_inkscape(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_inkscape(), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _fwd(p: Path) -> str:
    """Return a forward-slash path string safe for Inkscape action strings."""
    return p.as_posix()


# ── PNG pre-processing ────────────────────────────────────────────────────────

# Quantize to flat colors before tracing so Inkscape sees clean palette
# boundaries instead of JPEG gradients — dramatically reduces path count
# and eliminates duplicate near-color layers.
IS_CALL_QUANTIZE = True
_QUANTIZE_COLORS = 16


_QUANT_SAMPLES = 200_000


def _image_quantization(img: Image.Image, color_count: int = 8) -> Image.Image:
    """
    Reduce to `color_count` colours by k-means in CIELAB (perceptual error).
    PIL's median cut splits colour space by pixel COUNT: small saturated areas
    (the orange and red figures of a logo on a large teal field) share a box
    with their big neighbours and come out as a muddy average (brown). k-means
    minimises the colour error itself, so distinct hues keep a cluster.
    Measured: UEFA logo mean dE 17.5 -> 4.5, Instagram 3.4 -> 2.6.
    """
    import cv2

    from pipeline.palette import _nearest, lab_to_rgb, rgb_to_lab

    rgb = np.asarray(img.convert("RGB"))
    lab = rgb_to_lab(rgb).reshape(-1, 3).astype(np.float32)
    sample = lab
    if len(lab) > _QUANT_SAMPLES:
        sample = lab[np.random.default_rng(0).choice(len(lab), _QUANT_SAMPLES, replace=False)]
    k = int(min(color_count, len(np.unique(sample[:50_000].round(0), axis=0))))
    if k < 2:
        return Image.fromarray(rgb)
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, _, centers = cv2.kmeans(np.ascontiguousarray(sample), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    idx, _ = _nearest(lab, centers.astype(np.float32))
    out = lab_to_rgb(centers.reshape(-1, 1, 3)).reshape(-1, 3)[idx]
    return Image.fromarray(out.reshape(rgb.shape))


_BLEED_PX = 12   # edge colours are extended this far into the transparent area


def _bleed_edges(rgba: np.ndarray) -> np.ndarray:
    """
    RGB for tracing a transparent image: opaque pixels (alpha >= ALPHA_THRESHOLD,
    the area the caller clips to) keep their colour; transparent pixels within
    _BLEED_PX of them take the colour of the nearest opaque pixel; the rest is
    white. Compositing the anti-aliased edge onto white instead mixes every edge
    colour with white (black -> grey/tan, red -> pink); the tracer's smoothing
    and colour quantization then turn those blends into a ring of extra layers
    that the clip cuts in half — a coloured outline on the transparent
    background. With bled edges the band outside the shape has the shape's own
    colours, and the only white boundary lies outside the clip.
    """
    from scipy.ndimage import distance_transform_edt

    from pipeline.imaging import ALPHA_THRESHOLD

    solid = rgba[:, :, 3] >= ALPHA_THRESHOLD
    out = np.full(rgba.shape[:2] + (3,), 255, np.uint8)
    if not solid.any():
        return out
    out[solid] = rgba[solid, :3]
    dist, (iy, ix) = distance_transform_edt(~solid, return_indices=True)
    band = ~solid & (dist <= _BLEED_PX)
    out[band] = rgba[iy[band], ix[band], :3]
    return out


def _flatten_on_white(img: Image.Image) -> Image.Image:
    """Composite onto white (edge colours bled first) so transparent pixels don't become black."""
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = np.asarray(img.convert("RGBA"))
        if rgba[:, :, 3].min() == 255:
            return Image.fromarray(np.ascontiguousarray(rgba[:, :, :3]))
        return Image.fromarray(_bleed_edges(rgba))
    return img.convert("RGB")


def _preprocess_for_trace(input_png: str, quantize: bool = True) -> str:
    """
    Flatten transparency onto white and (optionally) quantize before Inkscape
    tracing. Returns path to a temp file that must be deleted by the caller.
    """
    with Image.open(input_png) as img:
        rgb = _flatten_on_white(img)
        result = _image_quantization(rgb, _QUANTIZE_COLORS) if (quantize and IS_CALL_QUANTIZE) else rgb

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False, dir=tempfile.gettempdir())
    result.save(tmp.name, format="PNG")
    tmp.close()
    return tmp.name


# ── PNG → SVG ──────────────────────────────────────────────────────────────────

# Trace parameters: scans, smooth, stack, remove_background, speckles,
#                   smooth_corners, optimize
#
# scans=16         — 16 passes catches all major color layers without over-splitting
# smooth=true      — smooth path curves
# stack=true       — stack overlapping paths (layered color effect)
# remove_background=false — keep the base layer (prevents transparent text)
# speckles=10      — ignore regions < 10px; low enough for detail, high enough to skip noise
# smooth_corners=1.0 — higher = smoother curve corners
# optimize=0.2     — path node reduction
_TRACE_ARGS = "16,true,true,false,10,1,0.2"


def _trace_args(scans: int | None) -> str:
    if scans is None:
        return _TRACE_ARGS
    # Palette-snapped input: exactly `scans` colours, and smooth=false — Inkscape's
    # pre-trace blur would re-create the in-between halo colours we removed.
    # Specks are already removed by the palette step, so only drop sub-dot
    # noise here (a full stop in small text is ~9 px at working size).
    args = _TRACE_ARGS.split(",")
    args[0], args[1], args[4] = str(max(2, min(int(scans), 64))), "false", "4"
    return ",".join(args)

def png_to_svg(input_png: str, output_svg: str, scans: int | None = None) -> None:
    """
    Vectorize a PNG to SVG using Inkscape's bitmap tracer.

    Flattens transparency onto white before tracing. With `scans` the input is
    expected to be palette-snapped already (pipeline.palette) and is traced
    with exactly that many colour scans; without it the image is quantized to
    _QUANTIZE_COLORS first. Raises VectorizationError if the trace yields no
    vector paths — the old behaviour of embedding the bitmap in an SVG wrapper
    produced a fake "vector".
    """
    inp_preprocessed = _preprocess_for_trace(input_png, quantize=scans is None)
    inp = Path(inp_preprocessed).resolve()
    out = Path(output_svg).resolve()

    try:
        actions = ";".join([
            f"file-open:{_fwd(inp)}",
            "select-all",
            f"object-trace:{_trace_args(scans)}",
            f"export-filename:{_fwd(out)}",
            "export-type:svg",
            "export-do",
        ])

        result = _run_inkscape(["--actions", actions])

        if out.exists() and _has_paths(out):
            _strip_raster_images(out)
            return

        detail = result.stderr.strip()[:300] if result.stderr else ""
        raise VectorizationError(
            "Inkscape trace produced no vector paths"
            + (f" (exit {result.returncode}): {detail}" if detail else ".")
        )

    finally:
        try:
            os.unlink(inp_preprocessed)
        except OSError:
            pass


def _has_paths(svg_path: Path) -> bool:
    text = svg_path.read_text(encoding="utf-8", errors="replace")
    return bool(re.search(r"<path\b", text))


def _strip_raster_images(svg_path: Path) -> None:
    """Remove embedded <image> elements from SVG, keeping only vector paths."""
    text = svg_path.read_text(encoding="utf-8")
    text = re.sub(r"<image\b[^>]*/\s*>", "", text, flags=re.DOTALL)
    text = re.sub(r"<image\b[^>]*>.*?</image>", "", text, flags=re.DOTALL)
    svg_path.write_text(text, encoding="utf-8")


# ── Binary mask → SVG ────────────────────────────────────────────────────────
# Masks on disk: black(0)=segment, white(255)=background (inverted from SAM 2).
# Potrace traces dark regions — correct for our format.
# OpenCV fallback: findContours on inverted (white=segment) → polygon paths.


def _potrace_exe() -> str | None:
    return shutil.which("potrace")


def _clean_potrace_svg(svg_path: Path) -> None:
    """Strip fill attributes so compose.py can apply region colors via cascade."""
    text = svg_path.read_text(encoding="utf-8")
    text = re.sub(r'\s+fill="[^"]*"', "", text)
    text = re.sub(r'\s+stroke="[^"]*"', "", text)
    svg_path.write_text(text, encoding="utf-8")


POTRACE_TURDSIZE = 4      # specks are already removed by pipeline.palette
POTRACE_ALPHAMAX = 1.0    # corner threshold (0 = all corners sharp, 1.33 = no corners)
POTRACE_OPTTOLERANCE = 0.2


def _trace_with_potrace(mask_png: str, output_svg: str, turdsize: int = POTRACE_TURDSIZE,
                        alphamax: float = POTRACE_ALPHAMAX,
                        opttolerance: float = POTRACE_OPTTOLERANCE) -> None:
    # Potrace on Windows only accepts PNM/BMP — convert PNG to BMP first.
    bmp_path = Path(mask_png).with_suffix(".bmp")
    try:
        with Image.open(mask_png) as im:
            im.convert("L").save(str(bmp_path), format="BMP")

        result = subprocess.run(
            [
                _potrace_exe(),
                str(bmp_path),
                "--svg",
                "--turdsize", str(int(turdsize)),
                "--alphamax", str(min(1.33, max(0.0, float(alphamax)))),
                "--opttolerance", str(float(max(0.0, opttolerance))),
                "-o", output_svg,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        try:
            bmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    out = Path(output_svg)
    if result.returncode != 0 or not out.exists() or not _has_paths(out):
        raise RuntimeError(f"Potrace failed: {result.stderr.strip()[:300]}")
    _clean_potrace_svg(out)


def _trace_with_opencv(mask_png: str, output_svg: str) -> None:
    """
    Contour-based SVG trace — fallback when Potrace is unavailable.
    Reads the inverted mask (black=segment), re-inverts for findContours,
    then converts contours to SVG polygon paths.
    """
    try:
        import cv2
    except ImportError:
        raise RuntimeError(
            "Neither 'potrace' (CLI) nor 'opencv-python' (pip) is available.\n"
            "Install one: choco install potrace  OR  pip install opencv-python"
        )

    mask = cv2.imread(mask_png, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"OpenCV could not read mask: {mask_png}")
    h, w = mask.shape

    # Re-invert: our masks are black=segment; findContours expects white=foreground
    fg = cv2.bitwise_not(mask)

    contours, _ = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS)
    if not contours:
        raise RuntimeError(f"No contours found in {mask_png}")

    path_elements = []
    for c in contours:
        if cv2.contourArea(c) < 4:
            continue
        eps = max(0.5, 0.002 * cv2.arcLength(c, True))
        simplified = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(simplified) < 3:
            continue
        d = "M " + " L ".join(f"{pt[0]},{pt[1]}" for pt in simplified) + " Z"
        path_elements.append(f'<path d="{d}"/>')

    if not path_elements:
        raise RuntimeError(f"No traceable contours in {mask_png}")

    svg = "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        *path_elements,
        "</svg>",
    ])
    Path(output_svg).write_text(svg, encoding="utf-8")


def trace_mask_to_svg(mask_png: str, output_svg: str, turdsize: int = POTRACE_TURDSIZE,
                      quiet: bool = False, *, alphamax: float = POTRACE_ALPHAMAX,
                      opttolerance: float = POTRACE_OPTTOLERANCE) -> None:
    """
    Trace a binary mask (black=segment, white=background) to SVG.
    Uses Potrace if on PATH (fast, smooth Bezier curves).
    Falls back to OpenCV contour tracing (polygon paths, no external binary needed).
    """
    if _potrace_exe():
        _trace_with_potrace(mask_png, output_svg, turdsize, alphamax, opttolerance)
        if not quiet:
            print(f"      [potrace] traced {Path(mask_png).name}")
    else:
        _trace_with_opencv(mask_png, output_svg)
        if not quiet:
            print(f"      [opencv]  traced {Path(mask_png).name}")


def trace_mask_array(mask, turdsize: int = POTRACE_TURDSIZE, *,
                     alphamax: float = POTRACE_ALPHAMAX,
                     opttolerance: float = POTRACE_OPTTOLERANCE) -> list[tuple[str | None, list[str]]]:
    """
    Trace a boolean mask (True = shape) and return path groups
    [(transform_or_None, [d, ...]), ...] in the mask's pixel coordinates.
    """
    import numpy as np
    from pipeline.svg_utils import read_path_groups

    if not np.asarray(mask).any():
        return []
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "mask.png"
        svg = Path(tmp) / "mask.svg"
        Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(png)
        try:
            trace_mask_to_svg(str(png), str(svg), turdsize=turdsize, quiet=True,
                              alphamax=alphamax, opttolerance=opttolerance)
        except RuntimeError:
            return []   # nothing traceable (all specks)
        return read_path_groups(svg.read_text(encoding="utf-8"))


def potrace_available() -> bool:
    return _potrace_exe() is not None


# ── SVG → EPS ─────────────────────────────────────────────────────────────────

def svg_to_eps(input_svg: str, output_eps: str) -> None:
    """Convert an SVG file to EPS using Inkscape."""
    inp = Path(input_svg).resolve()
    out = Path(output_eps).resolve()

    result = _run_inkscape([
        str(inp),
        "--export-type=eps",
        f"--export-filename={out}",
    ])

    if result.returncode != 0:
        raise RuntimeError(
            f"Inkscape SVG to EPS failed (exit {result.returncode}):\n"
            f"{result.stderr.strip()}"
        )

    if not out.exists():
        raise RuntimeError(f"Inkscape finished but EPS file not found at {out}")
