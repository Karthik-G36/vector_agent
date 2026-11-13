"""
Agent-guided vtracer parameter optimization.

After the initial vtracer trace, renders the SVG → PNG via Inkscape and
sends both the enhanced source PNG and the render to a vision model.
The model scores quality (1-10) and suggests better vtracer params.
This loop repeats until the score reaches the quality threshold or
max iterations are exhausted.

Guarantees:
  - The SVG left on disk is the best-scoring trace, never a worse later one.
  - The returned params are the ones that PRODUCED the best trace (not the
    model's suggestion for the next attempt).
  - Model-suggested params are type-checked and clamped to valid ranges.
  - A failed vision call or re-trace keeps the best result so far instead of
    failing the job.
"""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pipeline.token_tracker import tracker

_MAX_ITERATIONS = 3
_QUALITY_THRESHOLD = 7  # stop early once score reaches this

# (min, max, type) — ranges match the ones stated in the prompt to the model.
_PARAM_BOUNDS: dict[str, tuple[float, float, type]] = {
    "color_precision":  (1, 8, int),
    "filter_speckle":   (1, 64, int),
    "layer_difference": (1, 64, int),
    "corner_threshold": (1, 180, int),
    "length_threshold": (1.0, 10.0, float),
}
_TUNABLE = tuple(_PARAM_BOUNDS)


def clamp_params(suggested: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """
    Merge model-suggested tunables into current params, keeping only values
    that are real numbers, cast to the right type and clamped to range.
    Invalid or missing values keep the current setting.
    """
    clean = dict(current)
    for key, (lo, hi, cast) in _PARAM_BOUNDS.items():
        raw = suggested.get(key)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isnan(num) or math.isinf(num):
            continue
        num = max(lo, min(hi, num))
        clean[key] = int(round(num)) if cast is int else float(num)
    return clean


def _coerce_score(raw: Any) -> float:
    try:
        score = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(score):
        return 0.0
    return max(0.0, min(10.0, score))


def _b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def _render_svg_to_png(svg_path: str) -> str | None:
    """Render SVG → temp PNG via Inkscape. Returns path or None on failure."""
    from pipeline.vectorize import _inkscape
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    try:
        r = subprocess.run(
            [_inkscape(), svg_path,
             "--export-type=png",
             f"--export-filename={tmp.name}"],
            capture_output=True, text=True, timeout=60,
        )
        if r.returncode == 0 and Path(tmp.name).stat().st_size > 0:
            return tmp.name
    except Exception:
        pass
    Path(tmp.name).unlink(missing_ok=True)
    return None


def _ask_vision(enhanced_png: str, svg_render_png: str, params: dict) -> dict:
    """Send both images to the vision model for quality scoring + param suggestions."""
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = os.getenv("AGENT_MODEL", "gpt-4o")

    user_text = f"""You are a vectorization quality expert.

Compare these two images:
• Image 1 — enhanced source PNG (ground truth)
• Image 2 — vtracer SVG output rendered as PNG

Current vtracer parameters:
{json.dumps(params, indent=2)}

Identify quality problems (e.g. missing colors, noisy specks, too many/few color layers,
jagged edges, lost fine detail, over-simplified shapes).

Rate the SVG fidelity 1–10 (10 = perfect match to source).

Then provide optimal parameters to fix the issues. Valid ranges:
- color_precision  : 1–8   (higher = more colors captured; lower = simpler palette)
- filter_speckle   : 1–64  (higher = removes more noise dots; lower = keeps fine detail)
- layer_difference : 1–64  (higher = fewer color layers / simpler; lower = more layers)
- corner_threshold : 1–180 (higher = smoother corners; lower = sharper corners)
- length_threshold : 1.0–10.0 (higher = drops short paths / cleaner; lower = keeps detail)

Respond with ONLY a raw JSON object (no markdown fences):
{{
  "quality_score": <1-10>,
  "issues": "<one-sentence summary of main problems>",
  "color_precision": <int>,
  "filter_speckle": <int>,
  "layer_difference": <int>,
  "corner_threshold": <int>,
  "length_threshold": <float>
}}"""

    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        max_tokens=400,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{_b64(enhanced_png)}",
                    "detail": "high",
                }},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{_b64(svg_render_png)}",
                    "detail": "high",
                }},
            ],
        }],
    )
    usage = response.usage
    if usage:
        tracker.record(
            label="vtracer-agent (vision)",
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )
    result = json.loads(response.choices[0].message.content)
    if not isinstance(result, dict):
        raise ValueError("vision model did not return a JSON object")
    return result


def optimize(enhanced_png: str, svg_path: str, initial_params: dict,
             trace_png: str | None = None) -> dict:
    """
    Iteratively improve vtracer output quality via vision-model feedback.

    enhanced_png is what the vision model compares against; trace_png (default:
    enhanced_png) is the image re-traced with new params — the pipeline passes
    the palette-snapped image here so re-traces match the first trace's input.

    Each iteration:
      1. Renders the current SVG → PNG.
      2. Asks the model to score it and suggest new params.
      3. If score < threshold and iterations remain, re-traces with the
         (clamped) suggested params.

    On exit the best-scoring SVG is written back to svg_path.
    Returns the params that produced that SVG.
    """
    from pipeline.vtracer_convert import trace_with_params

    svg_file = Path(svg_path)
    current_params = dict(initial_params)
    current_svg = svg_file.read_bytes()

    best_score = -1.0
    best_params = dict(current_params)
    best_svg = current_svg

    try:
        for i in range(_MAX_ITERATIONS):
            print(f"      [vtracer-agent] iter {i + 1}/{_MAX_ITERATIONS} — rendering SVG for analysis...")

            render_png = _render_svg_to_png(svg_path)
            if render_png is None:
                print("      [vtracer-agent] SVG render failed — stopping optimization")
                break

            try:
                result = _ask_vision(enhanced_png, render_png, current_params)
            except Exception as e:
                print(f"      [vtracer-agent] vision call failed: {e}")
                break
            finally:
                Path(render_png).unlink(missing_ok=True)

            score = _coerce_score(result.get("quality_score"))
            print(f"      [vtracer-agent] score {score:g}/10 — {result.get('issues', '')}")

            if score > best_score:
                best_score = score
                best_params = dict(current_params)
                best_svg = current_svg

            if score >= _QUALITY_THRESHOLD:
                print(f"      [vtracer-agent] quality target reached ({score:g}/10)")
                break

            if i == _MAX_ITERATIONS - 1:
                break

            new_params = clamp_params(result, current_params)
            if new_params == current_params:
                print("      [vtracer-agent] no parameter change suggested — stopping")
                break

            changed = {k: new_params[k] for k in _TUNABLE if new_params.get(k) != current_params.get(k)}
            print(f"      [vtracer-agent] re-tracing with: {changed}")
            try:
                trace_with_params(trace_png or enhanced_png, svg_path, new_params)
            except Exception as e:
                print(f"      [vtracer-agent] re-trace failed: {e}")
                break
            current_params = new_params
            current_svg = svg_file.read_bytes()
    finally:
        # Always leave the best-scoring trace on disk.
        svg_file.write_bytes(best_svg)

    print(f"      [vtracer-agent] optimization done — best score {max(best_score, 0):g}/10")
    return best_params
