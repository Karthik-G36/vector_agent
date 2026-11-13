"""
Text detection and recognition (OCR) — optional.

Uses Tesseract through pytesseract when both are installed; every function
degrades gracefully (no text found) when they are not, so the pipeline never
depends on OCR to produce an SVG.

Used for:
  - finding text so small lettering is traced at higher resolution and its
    counters (the hole in 'e', 'a', 'o') are protected, and
  - verifying the result: the text read from the rendered SVG must match the
    text read from the source (a missing or filled-in letter changes it).

Install: pip install pytesseract  +  the Tesseract binary
         (https://github.com/tesseract-ocr/tesseract; on PATH, or set TESSERACT_CMD)
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

MIN_CONFIDENCE = 60          # Tesseract word confidence (0-100)
MIN_WORD_CHARS = 2           # ignore single characters (noise-prone on artwork)
_DETECT_MAX_SIDE = 2400      # detection runs on a downscaled copy of large images
_READ_HEIGHT = 48            # crops are scaled to this text height before reading


@dataclass
class TextBox:
    text: str
    conf: float
    x: int
    y: int
    w: int
    h: int
    inverted: bool = False   # found on the inverted image (light text on dark)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def as_dict(self) -> dict:
        return {"text": self.text, "conf": round(self.conf, 1), "bbox": [self.x, self.y, self.w, self.h]}


# Standard install folders, searched when `tesseract` is not on PATH (e.g. an
# API server started from a service or a shell with a different PATH).
_TESSERACT_CANDIDATES = [
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),   # per-user install
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%USERPROFILE%\scoop\apps\tesseract\current\tesseract.exe"),
    r"C:\ProgramData\chocolatey\bin\tesseract.exe",
    "/opt/homebrew/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/usr/bin/tesseract",
]

unavailable_reason = ""


def find_tesseract() -> str | None:
    """TESSERACT_CMD, then PATH, then the standard install folders."""
    import shutil

    cmd = os.getenv("TESSERACT_CMD")
    if cmd:
        return cmd if os.path.isfile(cmd) or shutil.which(cmd) else None
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _TESSERACT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    return None


@lru_cache(maxsize=1)
def available() -> bool:
    """True when pytesseract and the Tesseract binary are usable (see unavailable_reason)."""
    global unavailable_reason
    if os.getenv("OCR_ENABLED", "true").lower() == "false":
        unavailable_reason = "disabled (OCR_ENABLED=false)"
        return False
    try:
        import pytesseract
    except ImportError:
        unavailable_reason = "pytesseract is not installed in this Python environment (pip install pytesseract)"
        return False
    cmd = find_tesseract()
    if cmd is None:
        unavailable_reason = ("Tesseract binary not found on PATH, in the standard install folders, "
                              "or at TESSERACT_CMD")
        return False
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        unavailable_reason = f"Tesseract at {cmd} did not run: {exc}"
        return False
    unavailable_reason = ""
    return True


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def similarity(a: str, b: str) -> float:
    """Similarity of two OCR strings, ignoring case, spaces and punctuation."""
    na, nb = _normalize(a), _normalize(b)
    if not na and not nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]), cv2.COLOR_RGB2GRAY)


def _words(gray: np.ndarray, psm: int, inverted: bool = False) -> list[TextBox]:
    import pytesseract
    data = pytesseract.image_to_data(gray, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    out = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < MIN_CONFIDENCE or len(_normalize(word)) < MIN_WORD_CHARS:
            continue
        out.append(TextBox(word, conf, int(data["left"][i]), int(data["top"][i]),
                           int(data["width"][i]), int(data["height"][i]), inverted))
    return out


def _iou(a: TextBox, b: TextBox) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union else 0.0


def detect_text(rgb: np.ndarray) -> list[TextBox]:
    """
    Words in the image with their boxes (image pixel coordinates). Runs on the
    grey image and its inverse, so dark-on-light and light-on-dark text are
    both found. Returns [] when OCR is unavailable.
    """
    if not available():
        return []
    gray = _gray(rgb)
    h, w = gray.shape
    scale = min(1.0, _DETECT_MAX_SIDE / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    found: list[TextBox] = []
    try:
        # Sparse-text mode finds scattered labels; automatic layout finds lines
        # that sparse mode misses (e.g. "Industrieanlagenbau" in a logo).
        for img, psm, inv in ((gray, 11, False), (255 - gray, 11, True), (gray, 3, False), (255 - gray, 3, True)):
            for box in _words(img, psm=psm, inverted=inv):
                if all(_iou(box, f) < 0.5 for f in found):
                    found.append(box)
                else:
                    for i, f in enumerate(found):
                        if _iou(box, f) >= 0.5 and box.conf > f.conf:
                            found[i] = box
    except Exception as exc:   # OCR must never break vectorization
        print(f"      [ocr] detection failed: {exc}")
        return []
    if scale < 1.0:
        inv = 1.0 / scale
        found = [TextBox(b.text, b.conf, int(b.x * inv), int(b.y * inv), int(np.ceil(b.w * inv)),
                         int(np.ceil(b.h * inv)), b.inverted) for b in found]
    return found


def read_text(rgb_crop: np.ndarray, inverted: bool | None = None) -> str:
    """
    Read one line of text from a crop. The crop is binarized (Otsu) with the
    minority class — the text — made dark, so a noisy JPEG source and a clean
    flat-colour render of the same letters read the same; only the letter
    SHAPES matter. (`inverted` is accepted for compatibility; polarity is
    detected automatically.)
    """
    if not available() or rgb_crop.size == 0:
        return ""
    import pytesseract
    gray = _gray(rgb_crop)
    h = gray.shape[0]
    if h and h != _READ_HEIGHT:
        f = _READ_HEIGHT / h
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * f)), _READ_HEIGHT),
                          interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (binary == 0).mean() > 0.5:
        binary = 255 - binary
    binary = cv2.copyMakeBorder(binary, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        return pytesseract.image_to_string(binary, config="--psm 7").strip()
    except Exception:
        return ""
