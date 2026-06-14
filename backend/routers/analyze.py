"""FastAPI routes: analyze, status, agent health, artifact serving."""
from __future__ import annotations

import importlib
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from adapters.base import AGENT_DIRS, SYS_PATH_LOCK
from deeptrace_core import media_utils, orchestrator, status_store
from deeptrace_core.artifact_utils import resolve_artifact

router = APIRouter()


@router.post("/api/analyze")
async def analyze(file: UploadFile = File(...),
                  demo_mode: bool = Form(False),
                  caption: str = Form(""),
                  ocr_text: str = Form("")):
    if demo_mode:
        return JSONResponse(orchestrator.demo_result())

    safe_name = media_utils.sanitize_filename(file.filename or "upload")
    ext = Path(safe_name).suffix.lower()
    if ext not in (media_utils.IMAGE_EXTS | media_utils.VIDEO_EXTS):
        raise HTTPException(status_code=415, detail=f"unsupported file type: {ext or '(none)'}")

    # Stage the upload in an isolated temp directory (NOT under outputs/<scan_id>).
    # The orchestrator's analyze_media() generates its own unique scan_id and
    # output folder tree from the staged file path below, so we avoid both
    # filename-derived scan-id collisions and orphaned duplicate folder trees.
    staging_dir = Path(tempfile.mkdtemp(prefix="deeptrace_upload_"))
    dest = staging_dir / safe_name
    try:
        try:
            written = 0
            with dest.open("wb") as f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > media_utils.MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="file too large")
                    f.write(chunk)
        finally:
            await file.close()

        try:
            media_utils.validate_upload(dest)
        except media_utils.UnsupportedMediaError as exc:
            raise HTTPException(status_code=415, detail=str(exc))

        try:
            result = orchestrator.analyze_media(str(dest), caption=caption, ocr_text=ocr_text,
                                                demo_mode=False)
        except HTTPException:
            raise
        except Exception as exc:
            # never leak a stack trace
            raise HTTPException(status_code=500, detail=f"analysis_error: {type(exc).__name__}")
        return JSONResponse(result)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


@router.get("/api/scan/{scan_id}/status")
async def scan_status(scan_id: str):
    # NOTE: scan_id acts as a bearer capability (an unguessable-ish opaque
    # token), not as an authenticated resource identifier. Anyone who knows or
    # observes a scan_id can read its status. This is an intentional demo
    # tradeoff (see #26 in CODE_REVIEW_FINDINGS.md) -- add real authN/authZ
    # before any multi-tenant deployment.
    s = status_store.get_status(scan_id)
    if not s:
        raise HTTPException(status_code=404, detail="unknown scan_id")
    return s


@router.get("/api/artifacts/{scan_id}/{filename}")
async def get_artifact(scan_id: str, filename: str):
    # NOTE: scan_id acts as a bearer capability here too -- no ownership check
    # is performed. Intentional demo tradeoff, see #26 in CODE_REVIEW_FINDINGS.md.
    path = resolve_artifact(scan_id, filename)
    if not path:
        return JSONResponse({"error": "artifact_not_found"}, status_code=404)
    return FileResponse(str(path))


@router.get("/health")
@router.get("/api/health")
async def health():
    return {"status": "ok", "service": "DeepTrace AI Backend",
            "version": "1.0.0", "demo_mode_available": True}


# Map agent id -> a cheap import probe (no heavy model loading).
_PROBE = {
    "agent_1": ("agent1", AGENT_DIRS["agent_1"] / "src"),
    "agent_2": ("agent2", AGENT_DIRS["agent_2"] / "src"),
    "agent_3": ("temporal_agent", AGENT_DIRS["agent_3"]),
    "agent_5": ("agent5_semantic_inspector", AGENT_DIRS["agent_5"]),
}


@router.get("/api/agents/status")
async def agents_status():
    import sys
    out = {}
    # Guard sys.path mutation + import + cleanup with a shared lock: this
    # endpoint can race with analyze_media's agent thread pool, which performs
    # the same kind of temporary sys.path manipulation (see #7/#8).
    with SYS_PATH_LOCK:
        for aid, (mod, path) in _PROBE.items():
            sp = str(path)
            added = sp not in sys.path
            if added:
                sys.path.insert(0, sp)
            try:
                importlib.import_module(mod)
                out[aid] = "available"
            except ModuleNotFoundError as exc:
                out[aid] = f"dependency_missing:{exc.name}"
            except Exception:
                out[aid] = "entrypoint_missing"
            finally:
                if added and sp in sys.path:
                    sys.path.remove(sp)
    # Agent 4 is subprocess/staged + heavy: skip deep probe.
    src4 = AGENT_DIRS["agent_4"] / "src" / "stage6_avsync_agent.py"
    out["agent_4"] = "available" if src4.exists() else "entrypoint_missing"
    out["agent_4_note"] = "skipped_in_status_check_because_heavy (subprocess/whisper)"
    return out
