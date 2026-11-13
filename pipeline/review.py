"""
Optional vision-model review of a traced SVG (VLM_REVIEW=true / --vlm-review).

Unlike the old vtracer agent (one score + global parameter guesses), the
model receives the source, the rendered vector, and the objective metrics
from pipeline.quality, and must return LOCATED defects. Each defect becomes
an Issue that the repair loop fixes like any measured issue. The model never
changes parameters directly, and an API failure just means "no extra issues".

Requires OPENAI_API_KEY. Model: REVIEW_MODEL (default gpt-4o).
"""
from __future__ import annotations

import base64
import io
import json
import os

from PIL import Image

from pipeline.quality import Issue, QualityReport
from pipeline.token_tracker import tracker

_MAX_SIDE = 1024
_MAX_ISSUES = 12


def _png_b64(path: str) -> tuple[str, tuple[int, int]]:
    with Image.open(path) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
        size = im.size
        im.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), size


def parse_issues(payload: dict, size: tuple[int, int]) -> list[Issue]:
    """Convert the model's JSON (normalized boxes) into Issues in working pixels."""
    w, h = size
    out = []
    for item in (payload.get("issues") or [])[:_MAX_ISSUES]:
        if not isinstance(item, dict):
            continue
        box = item.get("bbox")
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            continue
        try:
            x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
        except (TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        sev = item.get("severity") if item.get("severity") in ("high", "medium") else "medium"
        px0, py0, px1, py1 = round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)
        out.append(Issue("vlm", (px0, py0, max(1, px1 - px0), max(1, py1 - py0)),
                         sev, str(item.get("problem", ""))[:160]))
    return out


def review(source_png: str, render_png: str, report: QualityReport) -> list[Issue]:
    if not os.getenv("OPENAI_API_KEY"):
        print("      [vlm-review] skipped: OPENAI_API_KEY not set")
        return []
    try:
        from openai import OpenAI

        src_b64, size = _png_b64(source_png)
        ren_b64, _ = _png_b64(render_png)
        model = os.getenv("REVIEW_MODEL", "gpt-4o")
        measured = [i.as_dict() for i in report.repairable()[:15]]
        prompt = (
            "You are the quality reviewer of an image-to-vector converter.\n"
            "Image 1 is the source raster, image 2 is the rendered vector result.\n"
            f"Automatic checks already measured: {json.dumps(report.metrics)}\n"
            f"Known issues (pixel boxes on a {size[0]}x{size[1]} canvas): {json.dumps(measured)}\n\n"
            "Find additional VISIBLE defects of the vector compared with the source: missing or broken "
            "letters, filled-in letter counters, missing small elements, merged shapes, wrong colours, "
            "jagged or distorted outlines. Ignore differences you cannot see at normal viewing size.\n"
            "Respond with ONLY a JSON object: {\"issues\": [{\"bbox\": [x0, y0, x1, y1], "
            "\"problem\": \"...\", \"severity\": \"high\"|\"medium\"}]} where bbox is normalized 0-1 "
            "(left, top, right, bottom). Return {\"issues\": []} if the vector is faithful."
        )
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            max_tokens=700,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{src_b64}", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ren_b64}", "detail": "high"}},
            ]}],
        )
        usage = response.usage
        if usage:
            tracker.record(label="vlm-review", model=model, prompt_tokens=usage.prompt_tokens,
                           completion_tokens=usage.completion_tokens, total_tokens=usage.total_tokens)
        payload = json.loads(response.choices[0].message.content or "{}")
        return parse_issues(payload if isinstance(payload, dict) else {}, size)
    except Exception as exc:
        print(f"      [vlm-review] failed ({exc}); continuing with measured issues only")
        return []
