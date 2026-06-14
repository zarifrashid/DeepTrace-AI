from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent1 import analyze_file

app = FastAPI(
    title="DeepTrace Agent 1 — Facial Geometry Inspector V2.4",
    description="Standalone Agent 1 service for face identity, geometry, boundary, and local artifact evidence.",
    version="2.4.0",
)

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_BYTES = 80 * 1024 * 1024

# #72: clamp max_frames to a sane range so max_frames=0 can't force every request
# into the "no frames could be extracted" error branch, and very large values
# can't cause unbounded CPU/memory use.
MIN_FRAMES = 1
MAX_FRAMES = 30
DEFAULT_FRAMES = 12

# #32: retention policy for per-request output directories under outputs/api_*.
OUTPUTS_DIR = ROOT / "outputs"
RETENTION_MARKER = OUTPUTS_DIR / ".retention_marker"
RETENTION_MAX_AGE_SECONDS = 24 * 60 * 60  # prune dirs older than ~24h
RETENTION_CHECK_INTERVAL_SECONDS = 60 * 60  # only run the prune scan once per hour

# #79: minimal magic-byte signatures for images and video containers. Best-effort
# content sniff (not a full validator) to catch obviously mismatched/renamed files
# before they're handed to cv2/PIL downstream. Note: the `imghdr` stdlib module was
# considered but is removed as of Python 3.13 (PEP 594), so image signatures are
# checked directly here to avoid adding any new dependency.
_IMAGE_EXT_SIGNATURES = {
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".bmp": (b"BM",),
    ".webp": (b"RIFF",),  # RIFF....WEBP; WEBP marker checked separately below
}

_VIDEO_EXT_SIGNATURES = {
    ".mp4": (b"ftyp",),
    ".mov": (b"ftyp",),
    ".avi": (b"RIFF",),
    ".webm": (b"\x1a\x45\xdf\xa3",),
    ".mkv": (b"\x1a\x45\xdf\xa3",),
}


def _looks_like_media(content: bytes, ext: str) -> bool:
    """Best-effort content-sniffing check that the file matches its claimed extension.

    Checks the first few bytes against known magic numbers for image formats and
    video containers (e.g. `ftyp` for mp4/mov, `RIFF`/`AVI ` for avi, the EBML
    header for webm/mkv). Returns True if the content appears consistent with
    `ext`, or if the content is too short / the type is unrecognized (in which
    case we let downstream cv2/PIL handle the error gracefully rather than risk a
    false rejection).
    """
    if len(content) < 12:
        return True

    header = content[:16]

    if ext == ".webp":
        return header[:4] == b"RIFF" and content[8:12] == b"WEBP"

    if ext in _IMAGE_EXT_SIGNATURES:
        signatures = _IMAGE_EXT_SIGNATURES[ext]
        return any(header.startswith(sig) for sig in signatures)

    if ext in _VIDEO_EXT_SIGNATURES:
        signatures = _VIDEO_EXT_SIGNATURES[ext]
        if ext in (".mp4", ".mov"):
            # ISO base media file format: "ftyp" box type commonly appears at
            # offset 4, but allow scanning a small leading window.
            return any(sig in content[:32] for sig in signatures)
        if ext == ".avi":
            # RIFF....AVI  (AVI marker at offset 8).
            return header[:4] == b"RIFF" and content[8:11] == b"AVI"
        return any(header.startswith(sig) for sig in signatures)

    # Unknown/uncovered extension: don't block, let downstream handle it.
    return True


def _prune_old_outputs() -> None:
    """Delete sibling outputs/api_* directories older than the retention age.

    Rate-limited via a marker file so this scan doesn't run on every request.
    """
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

        now = time.time()
        if RETENTION_MARKER.exists():
            try:
                marker_age = now - RETENTION_MARKER.stat().st_mtime
            except OSError:
                marker_age = RETENTION_CHECK_INTERVAL_SECONDS + 1
            if marker_age < RETENTION_CHECK_INTERVAL_SECONDS:
                return

        for child in OUTPUTS_DIR.glob("api_*"):
            if not child.is_dir():
                continue
            try:
                age = now - child.stat().st_mtime
            except OSError:
                continue
            if age > RETENTION_MAX_AGE_SECONDS:
                shutil.rmtree(child, ignore_errors=True)

        try:
            RETENTION_MARKER.touch(exist_ok=True)
        except OSError:
            pass
    except Exception:
        # Retention is best-effort; never let it break a request.
        pass


@app.get("/")
def root():
    return {"status": "ok", "service": "DeepTrace Agent 1", "version": "2.4.0"}


@app.post("/analyze-agent1")
async def analyze_agent1(file: UploadFile = File(...), max_frames: int = Form(DEFAULT_FRAMES)):
    suffix = Path(file.filename or "upload.bin").suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="File too large. Max 80MB.")

    if not _looks_like_media(content, suffix):
        raise HTTPException(status_code=400, detail=f"File content does not match expected format for {suffix}")

    # #72: clamp max_frames to [MIN_FRAMES, MAX_FRAMES].
    max_frames = max(MIN_FRAMES, min(MAX_FRAMES, max_frames))

    # #32: prune old per-request output directories before creating a new one.
    _prune_old_outputs()

    tmp_dir = Path(tempfile.mkdtemp(prefix="agent1_"))
    out_dir = ROOT / "outputs" / f"api_{tmp_dir.name}"
    try:
        in_path = tmp_dir / f"input{suffix}"
        in_path.write_bytes(content)
        result = analyze_file(in_path, out_dir, max_frames=max_frames)
        return JSONResponse(content=result)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
