from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent2 import Agent2LightingPhysics

app = FastAPI(
    title="DeepTrace Agent 2 API",
    description="Standalone Lighting & Physics Inspector V2",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_SIZE = 80 * 1024 * 1024  # 80MB standalone limit
MIN_FRAMES = 1
MAX_FRAMES = 30
DEFAULT_FRAMES = 12

# Retention policy for per-request output directories under outputs/api_*.
OUTPUTS_DIR = ROOT / "outputs"
RETENTION_MARKER = OUTPUTS_DIR / ".retention_marker"
RETENTION_MAX_AGE_SECONDS = 24 * 60 * 60  # prune dirs older than ~24h
RETENTION_CHECK_INTERVAL_SECONDS = 60 * 60  # only run the prune scan once per hour

# Minimal magic-byte signatures for common image/video containers. This is a
# best-effort content sniff (not a full validator) to catch obviously
# mismatched/renamed files before they're handed to cv2/PIL.
_IMAGE_SIGNATURES = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"BM",  # BMP
    b"GIF87a",
    b"GIF89a",
    b"RIFF",  # WEBP (RIFF....WEBP)
)
_VIDEO_SIGNATURES_AT_START = (
    b"RIFF",  # AVI (RIFF....AVI )
    b"\x1aE\xdf\xa3",  # Matroska/WebM (EBML header)
)


def _looks_like_media(content: bytes, ext: str) -> bool:
    """Best-effort magic-byte sniff for image/video content.

    Returns True if the content appears to match a recognized image/video
    signature for the given extension, or if the content is too short to
    reliably inspect (let downstream cv2/PIL handle the error gracefully).
    """
    if len(content) < 12:
        return True

    header = content[:12]

    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}:
        return any(header.startswith(sig) for sig in _IMAGE_SIGNATURES)

    if ext in {".avi", ".webm", ".mkv"}:
        return any(header.startswith(sig) for sig in _VIDEO_SIGNATURES_AT_START)

    if ext in {".mp4", ".mov"}:
        # ISO base media file format: bytes 4-8 are "ftyp" (sometimes preceded
        # by other box types, but "ftyp" is overwhelmingly common at offset 4).
        return b"ftyp" in content[:32] or header.startswith(b"\x00\x00\x00")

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


@app.get("/health")
def health():
    return {"status": "ok", "agent": "lighting_physics", "version": "2.0.0"}


@app.post("/analyze-agent2")
async def analyze_agent2(
    file: UploadFile = File(...),
    max_frames: int = Form(DEFAULT_FRAMES),
):
    suffix = Path(file.filename or "upload.bin").suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {suffix}")

    content = await file.read()
    if len(content) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 80MB for this standalone API.")

    if not _looks_like_media(content, suffix):
        raise HTTPException(status_code=400, detail=f"File content does not match expected format for {suffix}")

    # Clamp max_frames to a sane range so a 0/negative value can't force every
    # request into the no-frames error branch, and a very large value can't
    # cause unbounded CPU/memory use.
    max_frames = max(MIN_FRAMES, min(MAX_FRAMES, max_frames))

    _prune_old_outputs()

    tmp_dir = Path(tempfile.mkdtemp(prefix="agent2_"))
    output_dir = ROOT / "outputs" / f"api_{tmp_dir.name}"
    try:
        input_path = tmp_dir / f"input{suffix}"
        input_path.write_bytes(content)
        agent = Agent2LightingPhysics(max_frames=max_frames)
        result = agent.analyze(input_path, output_dir)
        return JSONResponse(content=result.to_dict())
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
