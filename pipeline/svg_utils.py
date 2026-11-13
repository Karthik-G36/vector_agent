"""
SVG helpers shared by the tracers and the compositor.

  read_path_groups()          — extract path data together with the accumulated
                                ancestor transforms (Potrace wraps every path in
                                translate(0,H) scale(0.1,-0.1); dropping it puts
                                the shapes 10x too large and upside down).
  normalize_svg_dimensions()  — set the root width/height to the SOURCE image
                                size while keeping the traced coordinate system
                                in the viewBox.
  apply_alpha_clip()          — clip a traced SVG to a binary alpha mask so
                                transparent areas stay transparent.
  count_vector_shapes()       — number of drawable vector elements.
  minify_svg()                — strip editor metadata, round coordinates.
  remap_fills()               — snap fill colours to an exact palette.
"""
from __future__ import annotations

import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

_SHAPE_TAGS = ("path", "rect", "circle", "ellipse", "polygon", "polyline", "line")
_ROOT_TAG_RE = re.compile(r"<svg\b[^>]*>", re.DOTALL)
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_path_groups(svg_text: str) -> list[tuple[str | None, list[str]]]:
    """
    Return [(transform_or_None, [d, ...]), ...] with each path's full ancestor
    transform chain (outermost first), grouped by identical transform.
    """
    root = ET.fromstring(svg_text.encode("utf-8"))
    groups: dict[str | None, list[str]] = {}

    def walk(elem: ET.Element, chain: list[str]) -> None:
        tag = _local(elem.tag)
        if tag in ("defs", "clipPath", "mask", "metadata", "title", "desc"):
            return
        own = elem.attrib.get("transform")
        here = chain + [own] if own else chain
        if tag == "path":
            d = elem.attrib.get("d", "").strip()
            if d:
                key = " ".join(here) if here else None
                groups.setdefault(key, []).append(d)
        for child in elem:
            walk(child, here)

    walk(root, [])
    return list(groups.items())


def _root_attr(root_tag: str, name: str) -> str | None:
    m = re.search(rf'\s{name}="([^"]*)"', root_tag)
    return m.group(1) if m else None


def svg_viewbox(svg_text: str) -> tuple[float, float, float, float] | None:
    """Return the root viewBox, or one derived from width/height if absent."""
    m = _ROOT_TAG_RE.search(svg_text)
    if not m:
        return None
    root_tag = m.group(0)
    vb = _root_attr(root_tag, "viewBox")
    if vb:
        nums = [float(n) for n in _NUM_RE.findall(vb)]
        if len(nums) == 4:
            return nums[0], nums[1], nums[2], nums[3]
    w, h = _root_attr(root_tag, "width"), _root_attr(root_tag, "height")
    if w and h:
        wn, hn = _NUM_RE.match(w.strip()), _NUM_RE.match(h.strip())
        if wn and hn:
            return 0.0, 0.0, float(wn.group(0)), float(hn.group(0))
    return None


def normalize_svg_dimensions(svg_path: str, width: int, height: int) -> None:
    """
    Make the SVG render at width x height px (the original image size).
    The existing viewBox (or one derived from the traced width/height) is
    kept, so all path coordinates scale losslessly.
    """
    p = Path(svg_path)
    text = p.read_text(encoding="utf-8")
    m = _ROOT_TAG_RE.search(text)
    if not m:
        raise ValueError(f"No <svg> root element in {svg_path}")

    root_tag = m.group(0)
    vb = svg_viewbox(text)
    new_tag = re.sub(r'\s(width|height|viewBox)="[^"]*"', "", root_tag)
    attrs = f' width="{width}" height="{height}"'
    if vb:
        attrs += ' viewBox="{:g} {:g} {:g} {:g}"'.format(*vb)
    new_tag = new_tag.replace("<svg", "<svg" + attrs, 1)

    p.write_text(text[: m.start()] + new_tag + text[m.end():], encoding="utf-8")


def count_vector_shapes(svg_text: str) -> int:
    return len(re.findall(rf"<(?:{'|'.join(_SHAPE_TAGS)})\b", svg_text))


def apply_alpha_clip(svg_path: str, alpha_mask_png: str) -> None:
    """
    Clip all content of svg_path to the opaque area of alpha_mask_png
    (black = opaque / keep, white = transparent / remove).

    The mask is traced with Potrace (or OpenCV) and inserted as a <clipPath>
    with clip-rule="evenodd" so holes (letter counters) stay open.
    """
    from PIL import Image
    from pipeline.vectorize import trace_mask_to_svg

    p = Path(svg_path)
    text = p.read_text(encoding="utf-8")
    vb = svg_viewbox(text)
    if vb is None:
        raise ValueError(f"Cannot determine coordinate system of {svg_path}")

    with Image.open(alpha_mask_png) as m:
        mask_w, mask_h = m.size

    with tempfile.TemporaryDirectory() as tmp:
        traced = Path(tmp) / "alpha.svg"
        trace_mask_to_svg(alpha_mask_png, str(traced))
        groups = read_path_groups(traced.read_text(encoding="utf-8"))

    if not groups:
        return

    # Map mask pixel space -> SVG user space (they differ if the tracer resized).
    vx, vy, vw, vh = vb
    base = f"translate({vx:g},{vy:g}) scale({vw / mask_w:g},{vh / mask_h:g})"
    clip_paths = []
    for transform, ds in groups:
        full = f"{base} {transform}" if transform else base
        clip_paths.append(
            f'<path transform="{full}" clip-rule="evenodd" d="{" ".join(ds)}"/>'
        )

    m = _ROOT_TAG_RE.search(text)
    close = text.rfind("</svg>")
    if not m or close == -1:
        raise ValueError(f"Malformed SVG: {svg_path}")

    opening = (
        '\n<defs><clipPath id="va-alpha-clip" clipPathUnits="userSpaceOnUse">'
        + "".join(clip_paths)
        + '</clipPath></defs>\n<g clip-path="url(#va-alpha-clip)">\n'
    )
    new_text = text[: m.end()] + opening + text[m.end(): close] + "\n</g>\n" + text[close:]
    p.write_text(new_text, encoding="utf-8")


# ── Minification ──────────────────────────────────────────────────────────────

_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_NS = "http://www.w3.org/1999/xlink"
_EDITOR_NS = {
    "http://www.inkscape.org/namespaces/inkscape",
    "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://creativecommons.org/ns#",
    "http://purl.org/dc/elements/1.1/",
}
_REF_RE = re.compile(r'url\(#([^)\s]+)\)|href="#([^"]+)"')


def _ns(name: str) -> str:
    return name[1:].split("}", 1)[0] if name.startswith("{") else ""


def _round_numbers(value: str, precision: int) -> str:
    def fmt(m: re.Match) -> str:
        tok = m.group(0)
        if "." not in tok and "e" not in tok and "E" not in tok:
            return tok
        s = f"{float(tok):.{precision}f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return _NUM_RE.sub(fmt, value)


def minify_svg(svg_path: str, precision: int = 3) -> tuple[int, int]:
    """
    Remove editor metadata (Inkscape/Sodipodi namespaces, <metadata>, unused
    ids, comments, empty groups) and round path coordinates to
    `precision` decimals. Coordinates are in traced working-resolution pixels,
    so 3 decimals is far below visible precision even after the accumulation
    of relative path commands. Returns (bytes_before, bytes_after).
    """
    p = Path(svg_path)
    text = p.read_text(encoding="utf-8")
    root = ET.fromstring(text.encode("utf-8"))
    referenced = {a or b for a, b in _REF_RE.findall(text)}

    def clean(elem: ET.Element) -> None:
        for child in list(elem):
            if _ns(child.tag) in _EDITOR_NS or _local(child.tag) == "metadata":
                elem.remove(child)
                continue
            clean(child)
            if _local(child.tag) == "g" and len(child) == 0:
                elem.remove(child)
        for key in list(elem.attrib):
            if _ns(key) in _EDITOR_NS:
                del elem.attrib[key]
            elif key == "id" and elem.attrib[key] not in referenced:
                del elem.attrib[key]
            elif key in ("d", "points"):  # never transforms: small scale factors need full precision
                elem.attrib[key] = _round_numbers(elem.attrib[key], precision)

    clean(root)
    ET.register_namespace("", _SVG_NS)
    ET.register_namespace("xlink", _XLINK_NS)
    out = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    p.write_text(out, encoding="utf-8")
    return len(text.encode("utf-8")), len(out.encode("utf-8"))


_FILL_RE = re.compile(r'(fill[:=]\s*"?)#([0-9a-fA-F]{6})\b')


def remap_fills(svg_path: str, colors_rgb, max_delta_e: float = 8.0) -> int:
    """
    Snap every fill colour to the nearest palette colour (LAB distance) when
    within max_delta_e. Tracers re-quantize internally and drift a few units
    (#fdfdfe instead of #fefeff); this restores the exact palette.
    Returns the number of fills changed.
    """
    import numpy as np
    from pipeline.palette import rgb_to_lab

    palette = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
    pal_lab = rgb_to_lab(palette.reshape(-1, 1, 3)).reshape(-1, 3)
    p = Path(svg_path)
    text = p.read_text(encoding="utf-8")
    changed = 0

    def sub(m: re.Match) -> str:
        nonlocal changed
        hx = m.group(2)
        rgb = np.array([[[int(hx[i:i + 2], 16) for i in (0, 2, 4)]]], np.uint8)
        d = np.linalg.norm(pal_lab - rgb_to_lab(rgb).reshape(3), axis=1)
        k = int(d.argmin())
        if d[k] > max_delta_e:
            return m.group(0)
        new = "{:02x}{:02x}{:02x}".format(*(int(v) for v in palette[k]))
        if new != hx.lower():
            changed += 1
        return m.group(1) + "#" + new

    p.write_text(_FILL_RE.sub(sub, text), encoding="utf-8")
    return changed
