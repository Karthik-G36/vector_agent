"""
Vector Agent — FastAPI application.

Endpoints:
  POST /vectorize              Accept image (base64 or URL) + callback_url, return job_id immediately.
  GET  /status/{job_id}        Fallback polling — returns current job status.
  GET  /result/{job_id}/{file} Download SVG or EPS output file.

The primary notification mechanism is the webhook: once the job finishes
(or fails), the server POSTs the result payload to the client's callback_url.
GET /status is kept as a fallback for clients that cannot receive webhooks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import httpx
from dotenv import load_dotenv
load_dotenv()

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api import security
from api.job_store import JobStatus, create_job, get_job
from api.worker import submit_job
from pipeline.run import PipelineConfig

JOBS_DIR = Path("jobs")
JOBS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="Vector Agent API",
    description="Raster image → SVG + EPS via an async webhook pipeline.",
    version="1.0.0",
)


class VectorizeRequest(BaseModel):
    image: str = Field(
        ...,
        description=(
            "Either a base64 data URI ('data:image/png;base64,...') "
            "or a publicly reachable image URL."
        ),
    )
    callback_url: str = Field(..., description="URL the server will POST the result to")
    use_vtracer: bool = False
    use_vtracer_agent: bool = False
    use_esrgan: bool = False
    esrgan_tile: int = Field(512, ge=0, le=2048)
    remove_bg: bool = False
    use_sam2: bool = False
    call_agent: bool = False
    no_enhance: bool = False
    engine: Optional[Literal["smart", "inkscape", "vtracer"]] = Field(
        None, description="Tracing engine; default: smart when Potrace is installed, else inkscape")
    verify: bool = Field(True, description="Quality checks (and repair loop for the smart engine)")
    repair_rounds: int = Field(2, ge=0, le=4)
    vlm_review: bool = Field(False, description="Vision-model review of the result (needs OPENAI_API_KEY)")


async def _resolve_image(image: str) -> tuple[bytes, str]:
    """
    Returns (raw_bytes, file_extension).

    Accepts:
      - Base64 data URI : "data:image/png;base64,iVBORw0..."
      - Image URL       : "https://example.com/logo.png" (public hosts only)

    The file type is detected from the decoded content, not from the declared
    MIME type or URL suffix.
    """
    try:
        if image.startswith("data:"):
            img_bytes = security.decode_data_uri(image)
        else:
            img_bytes = await security.fetch_image_bytes(image)
        ext = security.validate_image_bytes(img_bytes)
    except security.InputTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except (security.UnsafeURLError, security.InvalidImageError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Image URL returned HTTP {exc.response.status_code}.",
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=422, detail=f"Failed to fetch image URL ({type(exc).__name__}).")

    return img_bytes, ext


@app.post("/vectorize", status_code=202)
async def vectorize(background_tasks: BackgroundTasks, req: VectorizeRequest):
    """
    Accept an image (base64 data URI or URL) and a callback_url.
    Returns a job_id immediately (< 1 s).

    When the pipeline finishes, the server POSTs to callback_url:

        {
          "job_id": "...",
          "status": "done" | "failed",
          "svg_url": "/result/{job_id}/image.svg",
          "eps_url": "/result/{job_id}/image.eps",
          "report_url": "/result/{job_id}/image_report.json",
          "quality": { "score": 99.7, "summary": "...", "issues": 0 },
          "token_usage": { "total_tokens": 3352, "breakdown": [...] },
          "error": "..."
        }
    """
    try:
        await security.resolve_safe(req.callback_url)
    except security.UnsafeURLError as exc:
        raise HTTPException(status_code=422, detail=f"callback_url rejected: {exc}")

    img_bytes, ext = await _resolve_image(req.image)

    job = create_job(req.callback_url)

    job_dir = JOBS_DIR / job.job_id
    job_dir.mkdir(parents=True)

    img_path = job_dir / f"image{ext}"
    img_path.write_bytes(img_bytes)

    out_dir = job_dir / "output"
    out_dir.mkdir()

    cfg = PipelineConfig(
        call_agent        = req.call_agent,
        use_vtracer       = req.use_vtracer,
        use_vtracer_agent = req.use_vtracer_agent,
        use_esrgan        = req.use_esrgan,
        esrgan_tile       = req.esrgan_tile,
        remove_bg         = req.remove_bg,
        use_sam2          = req.use_sam2,
        no_enhance        = req.no_enhance,
        engine            = req.engine,
        verify            = req.verify,
        repair_rounds     = req.repair_rounds,
        vlm_review        = req.vlm_review,
    )

    background_tasks.add_task(submit_job, job, img_path, out_dir, cfg)

    return {"job_id": job.job_id, "status": "queued"}


@app.get("/status/{job_id}")
async def status(job_id: str):
    """
    Fallback polling endpoint. Returns the current job status.
    Use the webhook (callback_url) as the primary notification mechanism.
    """
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.job_id,
        "status": job.status.value,
        "quality": job.quality,
        "error": job.error,
    }


@app.get("/result/{job_id}/{filename}")
async def result(job_id: str, filename: str):
    """Download an output file (SVG, EPS or the JSON quality report) by the URLs in the webhook payload."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail=f"Job is '{job.status.value}', not done yet")

    safe_name = Path(filename).name
    file_path = JOBS_DIR / job_id / "output" / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    if safe_name.endswith(".svg"):
        media_type = "image/svg+xml"
    elif safe_name.endswith(".json"):
        media_type = "application/json"
    else:
        media_type = "application/postscript"
    return FileResponse(str(file_path), media_type=media_type, filename=safe_name)
