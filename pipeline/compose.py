"""Compose per-region traced SVGs into a single layered SVG.

Vector Layer Assembly:
  - Each region keeps the transform its tracer wrote. Potrace wraps paths in
    translate(0,H) scale(0.1,-0.1); dropping it (the old behaviour) placed every
    shape 10x too large and upside down, mostly off-canvas.
  - Each region becomes ONE compound <path> with fill-rule="evenodd", so holes
    (letter counters in O, A, B, e) stay open no matter whether the tracer
    emitted them as sub-paths (Potrace) or separate contours (OpenCV).
  - Consecutive regions with similar colours share one <g> layer (never
    non-adjacent ones — that would change the paint order).
  - Layers are painted in the given order (segment.py: largest first, with
    stacked masks). The first layer is painted as a full background <rect>
    only when the source is opaque; for transparent sources
    it is traced like every other layer so transparency is preserved.
  - Ramer-Douglas-Peucker simplification on polygon (M/L/Z) paths.
"""
from __future__ import annotations

import re
from pathlib import Path

from pipeline.svg_utils import read_path_groups, svg_viewbox

# Consecutive regions whose colours are within this L-inf distance share one
# <g> layer.
_COLOR_MERGE_TOLERANCE = 20

# RDP epsilon: higher = more aggressive simplification, fewer anchor points.
_RDP_EPSILON = 0.5

# Warn thresholds for path count.
_PATH_COUNT_WARN  = 1000
_PATH_COUNT_ERROR = 5000


# ── RDP simplification ────────────────────────────────────────────────────────

def _rdp_simplify(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker line simplification (pure Python, no rdp package needed)."""
    if len(points) < 3:
        return points

    start, end = points[0], points[-1]
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    line_len = (dx * dx + dy * dy) ** 0.5

    max_dist = 0.0
    max_idx  = 0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        if line_len == 0:
            dist = ((px - start[0]) ** 2 + (py - start[1]) ** 2) ** 0.5
        else:
            dist = abs(dy * px - dx * py + end[0] * start[1] - end[1] * start[0]) / line_len
        if dist > max_dist:
            max_dist = dist
            max_idx  = i

    if max_dist > epsilon:
        left  = _rdp_simplify(points[:max_idx + 1], epsilon)
        right = _rdp_simplify(points[max_idx:],     epsilon)
        return left[:-1] + right
    return [start, end]


def _simplify_d(d: str, epsilon: float) -> str:
    """
    Apply RDP to a single absolute M…L…Z polygon. Paths with curves, relative
    commands or several sub-paths are returned unchanged.
    """
    if re.search(r"[a-zA-Y]", d.replace("M", "", 1).replace("L", "")):
        return d  # curves, relative commands, or multiple sub-paths
    tokens = re.findall(r"[-+]?\d*\.?\d+", d)
    coords = [float(t) for t in tokens]
    points = [(coords[i], coords[i + 1]) for i in range(0, len(coords) - 1, 2)]
    if len(points) < 3:
        return d
    simplified = _rdp_simplify(points, epsilon)
    if len(simplified) < 3:
        return d
    return "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in simplified) + " Z"


# ── Grouping ──────────────────────────────────────────────────────────────────

def _color_distance(c1: tuple, c2: tuple) -> int:
    return max(abs(a - b) for a, b in zip(c1, c2))


def _group_by_color(segments: list[dict], tolerance: int = _COLOR_MERGE_TOLERANCE) -> list[dict]:
    """
    Merge segments with similar dominant colours into one layer.
    Each layer holds a list of regions; each region is a list of
    (transform, [d, ...]) from read_path_groups().
    """
    groups: list[dict] = []
    for seg in segments:
        region = read_path_groups(seg["traced_svg"])
        if not region:
            continue
        color = seg["color"]
        gradient = seg.get("gradient")
        # Only merge into the layer directly below: merging into an earlier
        # layer would move this region under the layers painted in between.
        # Gradient-filled layers never merge (they would share one fill).
        if (groups and gradient is None and groups[-1]["gradient"] is None
                and _color_distance(color, groups[-1]["color"]) <= tolerance):
            groups[-1]["regions"].append(region)
        else:
            groups.append({"color": color, "regions": [region], "gradient": gradient})
    return groups


# ── Main entry point ─────────────────────────────────────────────────────────

def compose_svg(
    segments: list[dict],
    output_path: str,
    *,
    width: int | None = None,
    height: int | None = None,
    background_rect: bool = True,
    quiet: bool = False,
    merge_tolerance: int = _COLOR_MERGE_TOLERANCE,
) -> None:
    """
    Build a single layered SVG from per-region traces.

    segments: list of {"traced_svg": str, "color": (r, g, b)}
              ordered largest-first so the biggest region renders at the bottom.
    width/height: output size in px (defaults to the traced viewBox size).
    background_rect: paint the largest layer as a full-canvas rect. Pass False
              for transparent sources.
    merge_tolerance: consecutive layers within this L-inf colour distance share
              one <g> and ITS colour. Pass 0 when every colour is a deliberate
              ink (the smart engine's palette: two bands of a shading 15 apart
              must not be painted the same).
    """
    if not segments:
        raise ValueError("compose_svg: no segments provided")

    vb = svg_viewbox(segments[0]["traced_svg"])
    if vb is None:
        raise ValueError("compose_svg: cannot determine the traced coordinate system")
    vb_x, vb_y, vb_w, vb_h = vb
    out_w = width if width is not None else round(vb_w)
    out_h = height if height is not None else round(vb_h)

    groups = _group_by_color(segments, merge_tolerance)
    if not groups:
        raise ValueError("compose_svg: traced segments contain no paths")

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1"'
        f' width="{out_w}" height="{out_h}" viewBox="{vb_x:g} {vb_y:g} {vb_w:g} {vb_h:g}">',
    ]

    total_paths = 0
    defs: list[str] = []
    for i, g in enumerate(groups):
        r, g_val, b = g["color"]
        fill = f"#{r:02x}{g_val:02x}{b:02x}"
        grad = g.get("gradient")
        grad_ids: dict[str | None, str] = {}

        def grad_fill(transform: str | None) -> str:
            # A gradient in userSpaceOnUse is read in the painted element's own
            # user space (its transform included): one variant per transform.
            if transform not in grad_ids:
                gid = f"grad_{i}" + (f"_{len(grad_ids)}" if grad_ids else "")
                defs.append("    " + grad.svg_def(gid, transform))
                grad_ids[transform] = gid
            return f' fill="url(#{grad_ids[transform]})"'

        lines.append(f'  <g id="layer_{i}" fill="{fill}" fill-rule="evenodd" stroke="none">')
        if i == 0 and background_rect:
            f_attr = grad_fill(None) if grad else ""
            lines.append(f'    <rect x="{vb_x:g}" y="{vb_y:g}" width="{vb_w:g}" height="{vb_h:g}"{f_attr}/>')
            total_paths += 1
        else:
            for region in g["regions"]:
                for transform, ds in region:
                    compound = " ".join(_simplify_d(d, _RDP_EPSILON) for d in ds)
                    t_attr = f' transform="{transform}"' if transform else ""
                    f_attr = grad_fill(transform) if grad else ""
                    lines.append(f'    <path{t_attr}{f_attr} d="{compound}"/>')
                    total_paths += 1
        lines.append("  </g>")

    if defs:
        lines[2:2] = ["  <defs>", *defs, "  </defs>"]
    lines.append("</svg>")
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    if quiet:
        return
    if total_paths > _PATH_COUNT_ERROR:
        print(f"      [warn] {total_paths} paths — far too many (>5000). Increase Potrace --opttolerance or RDP epsilon.")
    elif total_paths > _PATH_COUNT_WARN:
        print(f"      [warn] {total_paths} paths — above 1000. Consider raising RDP epsilon if shapes look over-detailed.")
    else:
        print(f"      Composed {len(groups)} color layers, {total_paths} paths -> {output_path}")
