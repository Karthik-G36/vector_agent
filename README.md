# Vector Agent

Converts any raster image into a print-ready **SVG + EPS** vector file.

Two modes of operation: **CLI** for local use and a **REST API** with async webhook delivery for server use.

---

## Pipeline

```
Input image  (PNG, JPG, JPEG, WEBP, BMP, TIFF, GIF)
   │
   ▼  Step 1 — Enhance
   │  Default : ICC → sRGB (CMYK-safe), resize to working size, bilateral filter
   │  Optional: Real-ESRGAN AI upscale first               (USE_REALESRGAN=true)
   │  Optional: gpt-image-1 enhancement first              (CALL_AGENT=true)
   │
   ▼  Step 2 — Remove Background  (optional, REMOVE_BG=true)
   │  rembg U2Net model — strips background before tracing
   │
   ▼  Step 3 — Analyse
   │  Palette: perceptual (CIELAB) colours from flat areas; anti-alias / halo
   │  pixels go to the two colours they blend between; one colour per letter
   │  and per word; sub-pixel letter counters and hairlines kept.
   │  Feature size: thin strokes / tiny holes -> working image upscaled further.
   │  Text: OCR (Tesseract, optional) finds words for hi-res tracing + checks.
   │
   ▼  Step 4 — Plan + trace  (engine: --engine / VECTOR_ENGINE)
   │  smart (default when Potrace is installed):
   │     per colour layer: exact primitives (polygons with sharp corners,
   │     circles, ellipses) + Potrace curves; small text traced from a
   │     higher-resolution crop; then VERIFY -> REPAIR (see below)
   │  inkscape: Inkscape bitmap tracer (one scan per palette colour)
   │  vtracer : vtracer (USE_VTRACER=true; optional GPT-4o parameter agent)
   │  Photos / gradients are routed to Inkscape (a flat vector would posterize).
   │  Every engine is verified and gets a quality report.
   │
   ▼  Step 5 — SVG → EPS  (+ <name>_report.json)
      Inkscape PostScript export — print-ready EPS
```

### The smart engine: verify and repair

The smart engine checks its own output instead of trusting a single trace.
After tracing it renders the SVG and compares it with the analysed image:

| Check | What it catches |
|---|---|
| pixel accuracy, symmetric edge error, boundary F1 | shapes in the wrong place, wobbly outlines, extra contours |
| every region present | missing letters, dots, small elements |
| every hole preserved | filled-in counters (the inside of `e`, `a`, `o`) |
| OCR of every detected word | broken or missing text (source vs. vector reading) |

Each failure has a location. Boundary errors are clustered into local contour
regions; text crops use tighter Potrace curve fitting to retain glyph terminals
and counters. That area becomes a **detail region**: it is
re-analysed at higher resolution with no speck filter and traced again, and
only that area changes. The loop keeps the best-scoring result and stops when a
repair round no longer helps (at most `REPAIR_ROUNDS`, default 2).

OCR reports whether detection was unavailable, found qualifying text, or found
no text passing its confidence filters in `text_analysis`. OCR is only a
detection and verification aid: lettering remains outlined geometry, and an
OCR miss does not mean the image contains no text.

With `--vlm-review` (or `VLM_REVIEW=true`) a vision model additionally reviews
the result. It receives the measured issues and must return **located**
defects, which are repaired the same way. It never changes parameters itself,
and if the call fails the measured result stands.

**Working resolution:** small images are upscaled (up to 4x) so the long side
reaches 1200 px; images larger than 2400 px are scaled down. The edge-preserving
bilateral filter flattens JPEG noise without the halo rings that sharpening creates.
If the artwork has very thin strokes or tiny letter counters, the working image
is upscaled further (up to 3x, within `MAX_WORKING_MP`) so they survive tracing.

**Clean colour edges:** raster logos carry anti-aliasing and JPEG halo pixels
along every edge (e.g. a light-purple band between navy and white). The palette
step keeps those from becoming their own colour layer or outline: the palette is
estimated from flat areas only, and each edge pixel is assigned to one of the
two colours it is a blend of (never to an unrelated colour elsewhere in the
image). In the smart engine each colour's mask also covers the layers painted
above it, so neighbouring colours overlap and no background seam shows between them.

**Output guarantees:**
- The SVG/EPS has the **same width and height as the input image** (traced
  coordinates are kept in the `viewBox`).
- **Transparency is preserved** — transparent inputs (or `--remove-bg`) produce
  vectors with no background.
- The SVG contains **only vector geometry**. If tracing produces no paths the job
  fails with an error instead of returning a bitmap wrapped in an SVG.

---

## Quick Start (CLI)

### 1. Prerequisites

**Python 3.10+** required.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Inkscape >= 1.2** *(required for tracing and EPS export)*:

| Platform | Install |
|----------|---------|
| Windows  | https://inkscape.org/release/ — check "Add to PATH" during install |
| macOS    | `brew install inkscape` |
| Ubuntu   | `sudo apt install inkscape` |

**Environment:**

```bash
cp .env.example .env
# Edit .env — set OPENAI_API_KEY if using CALL_AGENT=true or USE_VTRACER_AGENT=true
```

### 2. Run

```bash
# Default pipeline (smart engine: trace, verify, repair → EPS + quality report)
python main.py logo.png

# Choose an engine explicitly
python main.py logo.png --engine smart
python main.py logo.png --engine inkscape

# Let a vision model review the result as well (needs OPENAI_API_KEY)
python main.py logo.png --vlm-review

# Faster: no verification / repair
python main.py logo.png --no-verify

# Use vtracer instead
python main.py logo.png --engine vtracer      # or --use-vtracer

# Use vtracer + GPT-4o agent to auto-tune tracing params
python main.py logo.png --use-vtracer --use-vtracer-agent

# AI upscale with Real-ESRGAN before tracing
python main.py logo.png --use-realesrgan

# Remove background before tracing
python main.py logo.png --remove-bg

# Skip enhancement entirely
python main.py logo.png --no-enhance

# Custom output directory
python main.py logo.png --output-dir ./results
```

Output files are saved to `./output/` by default:

| File | Description |
|------|-------------|
| `<name>_enhanced.png` | Enhanced / upscaled PNG |
| `<name>_work.png` | Further upscaled working image (only for fine detail) |
| `<name>.svg` | Vectorized SVG |
| `<name>.eps` | Print-ready EPS |
| `<name>_report.json` | Palette, text found, detail regions, quality score and every issue |

**Benchmark** several images / engines with the same checks:

```bash
python tools/benchmark.py logo1.png logo2.jpg --engines smart,inkscape,vtracer
```

**Tests:** `python -m unittest discover -s tests` (tests needing Inkscape,
Potrace or Tesseract skip themselves when those are not installed).

**Token usage** is printed at the end of every run that calls an OpenAI API:

```
=== OpenAI Token Usage ===
Call                    Model     Prompt  Completion     Total
──────────────────────────────────────────────────────────────
vtracer-agent (vision)  gpt-4o     3,276          76     3,352
──────────────────────────────────────────────────────────────
Session total                                             3,352
```

---

## REST API

The API is **asynchronous** — jobs run in the background and notify your server via a **webhook** when done. Each job can take 5–10 minutes; the HTTP response returns immediately with a `job_id`.

### Start the server

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Interactive docs: `http://localhost:8000/docs`

---

### POST `/vectorize`

Submit a vectorization job. Returns a `job_id` in under 1 second.

**Request body (JSON):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | string | Yes | Base64 data URI (`data:image/png;base64,...`) **or** a publicly reachable image URL |
| `callback_url` | string | Yes | Public URL the server will POST the result to when the job finishes |
| `use_vtracer` | bool | No | Use vtracer for PNG→SVG (default: `false`) |
| `use_vtracer_agent` | bool | No | Run GPT-4o vision agent to auto-tune vtracer params (default: `false`) |
| `use_esrgan` | bool | No | Run Real-ESRGAN AI upscale (default: `false`) |
| `esrgan_tile` | int | No | Real-ESRGAN tile size, 0–2048 (default: `512`) |
| `remove_bg` | bool | No | Remove background before tracing (default: `false`) |
| `use_sam2` | bool | No | Legacy layered mode — runs the smart engine (default: `false`) |
| `engine` | string | No | `smart`, `inkscape` or `vtracer` (default: smart if Potrace is installed) |
| `verify` | bool | No | Quality checks + repair loop (default: `true`) |
| `repair_rounds` | int | No | Max repair rounds, 0–4 (default: `2`) |
| `vlm_review` | bool | No | Vision-model review of the result (default: `false`) |
| `call_agent` | bool | No | Use gpt-image-1 for enhancement (default: `false`) |
| `no_enhance` | bool | No | Skip enhancement step entirely (default: `false`) |

**Input validation:**

- The image type is detected from the decoded content (PNG, JPEG, WEBP, BMP, TIFF, GIF).
- `image` URLs and `callback_url` must resolve to **public** IP addresses — localhost,
  private networks and cloud metadata endpoints are rejected with `422`
  (set `ALLOW_PRIVATE_URLS=true` for local development). Redirects are re-checked
  on every hop.
- Payloads over `MAX_DOWNLOAD_MB` (default 25 MB) or `MAX_IMAGE_PIXELS`
  (default 40 M pixels) are rejected with `413`.

**Example — image URL:**
```json
{
  "image": "https://example.com/logo.png",
  "callback_url": "https://your-app.com/webhook/vector-done",
  "use_vtracer": true
}
```

**Example — base64:**
```json
{
  "image": "data:image/png;base64,iVBORw0KGgo...",
  "callback_url": "https://your-app.com/webhook/vector-done",
  "use_vtracer": true,
  "use_vtracer_agent": true
}
```

**Response (HTTP 202):**
```json
{
  "job_id": "f3a9c12e-4b1d-4c2a-9f1e-123456789abc",
  "status": "queued"
}
```

---

### Webhook payload

When the job finishes the server POSTs to your `callback_url`. The webhook is retried up to **3 times** with 2 s / 5 s / 10 s backoff if your server returns a non-2xx response.

**On success:**
```json
{
  "job_id": "f3a9c12e-4b1d-4c2a-9f1e-123456789abc",
  "status": "done",
  "svg_url": "/result/f3a9c12e-.../image.svg",
  "eps_url": "/result/f3a9c12e-.../image.eps",
  "token_usage": {
    "total_tokens": 3352,
    "breakdown": [
      {
        "label": "vtracer-agent (vision)",
        "model": "gpt-4o",
        "prompt_tokens": 3276,
        "completion_tokens": 76,
        "total_tokens": 3352
      }
    ]
  }
}
```

**On failure:**
```json
{
  "job_id": "f3a9c12e-4b1d-4c2a-9f1e-123456789abc",
  "status": "failed",
  "error": "vtracer subprocess failed (exit 1): ..."
}
```

Use the `svg_url` / `eps_url` values to download files via `GET /result/{job_id}/{filename}`.

---

### GET `/status/{job_id}`

Fallback polling endpoint — use this if your server cannot receive webhooks.

**Response:**
```json
{
  "job_id": "f3a9c12e-...",
  "status": "processing",
  "error": null
}
```

| `status` value | Meaning |
|----------------|---------|
| `queued` | Job accepted, waiting to start |
| `processing` | Pipeline is running |
| `done` | Completed — files are ready |
| `failed` | Pipeline error — see `error` field |

---

### GET `/result/{job_id}/{filename}`

Download an output file using the `svg_url` or `eps_url` from the webhook payload.

```bash
curl -O http://localhost:8000/result/f3a9c12e-.../image.svg
curl -O http://localhost:8000/result/f3a9c12e-.../image.eps
```

Returns `404` if the job does not exist, `409` if the job is not yet done.

---

## Environment Variables

Copy `.env.example` to `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required when `CALL_AGENT=true` or `USE_VTRACER_AGENT=true` |
| `CALL_AGENT` | `false` | Use gpt-image-1 for image enhancement |
| `AGENT_MODEL` | `gpt-4o` | Model used by the vtracer vision agent |
| `USE_VTRACER` | `false` | Use vtracer for PNG→SVG instead of Inkscape |
| `USE_VTRACER_AGENT` | `false` | Run GPT-4o agent to auto-tune vtracer params |
| `USE_REALESRGAN` | `false` | Run Real-ESRGAN AI upscale before the enhance step |
| `REALESRGAN_TILE` | `512` | Real-ESRGAN tile size (`0` = full image, needs high VRAM) |
| `REMOVE_BG` | `false` | Remove background before tracing |
| `USE_SAM2` | `false` | Legacy layered mode — runs the smart engine |
| `VECTOR_ENGINE` | — | `smart`, `inkscape` or `vtracer`; overrides `USE_VTRACER` / `USE_SAM2` |
| `VERIFY` | `true` | Quality checks (and repair loop in the smart engine) |
| `REPAIR_ROUNDS` | `2` | Max repair rounds of the smart engine |
| `VLM_REVIEW` | `false` | Vision-model review (needs `OPENAI_API_KEY`) |
| `REVIEW_MODEL` | `gpt-4o` | Model used for the review |
| `FEATURE_SCALE` | `true` | Upscale further when strokes / letter counters are tiny |
| `MAX_WORKING_MP` | `10` | Pixel budget (megapixels) for the upscaled working image |
| `OCR_ENABLED` | `true` | Use Tesseract (if installed) to find and verify text |
| `TESSERACT_CMD` | — | Path to the Tesseract binary if it is not on PATH |
| `ALLOW_PRIVATE_URLS` | `false` | API: allow image/callback URLs on localhost or private networks (dev only) |
| `MAX_DOWNLOAD_MB` | `25` | API: maximum image download / base64 payload size |
| `MAX_IMAGE_PIXELS` | `40000000` | API: maximum decoded image size (width × height) |

CLI flags and API request fields override the corresponding env variable for that run.

---

## Optional Dependencies

### vtracer (recommended for gradient logos)

```bash
pip install vtracer
```

Better than Inkscape for logos with gradients — avoids concentric rings and color bleed. Falls back to Inkscape automatically on crash.

### Real-ESRGAN (AI upscaling)

Install PyTorch first (CPU-only, ~200 MB):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then:

```bash
pip install realesrgan basicsr facexlib gfpgan
```

Model weights (~67 MB) download automatically on first run.

### Tesseract OCR (recommended — text verification)

The smart engine uses OCR to find small text (traced at higher resolution) and
to verify that every word still reads the same in the vector. Without it the
pipeline still works; text-specific checks are skipped.

```bash
pip install pytesseract
# plus the Tesseract binary: https://github.com/tesseract-ocr/tesseract
#   Windows: UB-Mannheim installer, then add it to PATH (or set TESSERACT_CMD)
#   macOS:   brew install tesseract        Ubuntu: sudo apt install tesseract-ocr
```

### Potrace (required for the smart engine's curves)

Install the `potrace` CLI and put it on PATH (https://potrace.sourceforge.net).
Layered mode (`USE_SAM2=true`) and transparency clipping use it for smooth
Bézier curves; without it, OpenCV polygon tracing is used.

### rembg (background removal)

```bash
pip install rembg onnxruntime
```

U2Net model (~170 MB) downloaded automatically on first run.

---

## Project Structure

```
vector_agent/
├── main.py                    ← CLI entry point
├── api/
│   ├── app.py                 ← FastAPI application (endpoints)
│   ├── security.py            ← SSRF guard, size limits, image validation
│   ├── job_store.py           ← In-memory job state tracking
│   ├── webhook.py             ← Webhook dispatcher with retry/backoff
│   └── worker.py              ← Background job runner (ThreadPoolExecutor)
├── pipeline/
│   ├── run.py                 ← Core pipeline orchestration (CLI + API shared)
│   ├── imaging.py             ← Colour management, transparency, working size
│   ├── palette.py             ← Perceptual palette, halo removal, edge smoothing
│   ├── regions.py             ← Region map, hole counting, feature-size upscale
│   ├── shapes.py              ← Exact primitives: polygons, circles, ellipses
│   ├── textdetect.py          ← OCR (Tesseract): find and read words
│   ├── smart.py               ← Smart engine: plan, trace, verify, repair
│   ├── quality.py             ← The critic: render + compare, located issues
│   ├── review.py              ← Optional vision-model review (located defects)
│   ├── enhance.py             ← Resize + bilateral filter; optional gpt-image-1
│   ├── vectorize.py           ← Inkscape PNG→SVG and SVG→EPS
│   ├── svg_utils.py           ← Path parsing, dimensions, alpha clip, minify
│   ├── vtracer_convert.py     ← vtracer PNG→SVG (isolated subprocess)
│   ├── vtracer_agent.py       ← GPT-4o vision agent for vtracer param tuning
│   ├── upscale.py             ← Real-ESRGAN AI upscaling
│   ├── removebg.py            ← Background removal (rembg)
│   ├── segment.py             ← Stacked per-colour masks (legacy layered helper)
│   ├── compose.py             ← Layered SVG composition
│   └── token_tracker.py       ← OpenAI token usage tracking
├── tests/                     ← unittest suite (python -m unittest discover -s tests)
├── tools/benchmark.py         ← Run images through engines, tabulate quality
├── requirements.txt
├── .env.example
└── output/                    ← CLI output files (gitignored)
```

---

## Troubleshooting

**`Inkscape not found`**
→ Install Inkscape >= 1.2 from https://inkscape.org/release/ and ensure it is on your PATH.

**`OPENAI_API_KEY` missing in API mode**
→ The API reads from `.env` via `python-dotenv`. Ensure `.env` exists in the working directory where you run `uvicorn` and contains `OPENAI_API_KEY=sk-...`.

**`vision call failed: 'OPENAI_API_KEY'`**
→ Same as above — the `.env` file is not loaded. Required only when `use_vtracer_agent=true` or `call_agent=true`.

**Letters missing or letter counters filled in**
→ Use the smart engine (`--engine smart`, the default when Potrace is installed; note that `USE_VTRACER=true` in `.env` selects vtracer unless `VECTOR_ENGINE=smart` is set). Check `<name>_report.json`: `lost_holes`, `missing` and `text_mismatch` list what is still wrong and where.

**Thin outline / halo band around shapes, or muddy accent colours**
→ The run log prints the detected palette (`Palette: N colours [...] — flat-colour art`). If an image is reported as `continuous-tone (not snapped)` it is traced without palette clean-up; layered mode (`USE_SAM2=true`) always uses the palette.

**SVG has concentric rings on gradient logos**
→ Enable vtracer: `USE_VTRACER=true` in `.env` or `"use_vtracer": true` in the API request.

**Job fails with "trace produced no vector paths"**
→ The tracer found no shapes (e.g. a blank or fully transparent image). Verify Inkscape's `bin/` is on PATH and the input image is not corrupted. Earlier versions silently returned the bitmap wrapped in an SVG instead.

**`callback_url rejected` / `URL points to a non-public address`**
→ The API only talks to public hosts. For local testing set `ALLOW_PRIVATE_URLS=true`.

**vtracer crashes silently**
→ The pipeline automatically falls back to Inkscape. Usually a Python version incompatibility with the vtracer native extension.

**Webhook not received**
→ Use `GET /status/{job_id}` to check if the job completed. Check server logs for `[webhook]` lines — the server retries 3 times before giving up. Ensure your `callback_url` is publicly reachable from the server.
