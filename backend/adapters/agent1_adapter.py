"""
Agent 1 adapter — Facial Geometry Inspector (Talha).

Strategy: direct Python import of `agent1.analyze_file`. Agent 1 already
returns a near-DeepTrace dict; we map artifacts to URLs, recompute the
canonical verdict via schemas.normalize, and never let it crash the pipeline.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

from deeptrace_core import schemas
from deeptrace_core.artifact_utils import publish_artifact_map
from .base import AGENT_DIRS, temp_syspath

AGENT_ID = "agent_1"
_DIR = AGENT_DIRS[AGENT_ID]


def run(file_path: str, media_type: str, output_dir: str, scan_id: str,
        caption: str = "", ocr_text: str = "", demo_mode: bool = False,
        **_: Any) -> Dict[str, Any]:
    start = time.time()
    try:
        with temp_syspath(_DIR, _DIR / "src"):
            from agent1 import analyze_file  # type: ignore
            raw = analyze_file(file_path, output_dir=output_dir, max_frames=12)
    except Exception as exc:
        return schemas.failed_result(AGENT_ID, f"agent1_import_or_run_error: {exc}", time.time() - start)

    if not isinstance(raw, dict):
        return schemas.failed_result(AGENT_ID, "agent1 returned non-dict", time.time() - start)

    applicable = bool(raw.get("applicable", True))
    backend_status = (raw.get("evidence", {}) or {}).get("backend_status", {})
    real_face = bool((raw.get("evidence", {}) or {}).get("real_identity_embedding_available"))
    model_backend = "real" if (applicable and not raw.get("error")) else "unavailable"
    if applicable and not real_face:
        # detection used heuristic / center-fallback path
        model_backend = "fallback"

    artifacts = publish_artifact_map(scan_id, "agent1", raw.get("artifacts", {}) or {})

    warnings = []
    notes = (raw.get("evidence", {}) or {}).get("notes", [])
    if isinstance(notes, list):
        warnings = [n for n in notes if "install" in str(n).lower() or "fallback" in str(n).lower()]

    skip_reason = None
    if not applicable:
        skip_reason = "no_face_detected"

    candidate = {
        "agent_id": AGENT_ID,
        "score": raw.get("score", 0.0),
        "verdict": raw.get("verdict"),
        "confidence": raw.get("confidence", 0.0),
        "uncertainty": raw.get("uncertainty", 1.0),
        "applicable": applicable,
        "status": "completed" if not raw.get("error") else "failed",
        "skip_reason": skip_reason,
        "model_backend": model_backend,
        "evidence": raw.get("evidence", {}),
        "artifacts": artifacts,
        "warnings": warnings,
        "raw_output_path": str(Path(output_dir) / "result.json"),
        "processing_time": raw.get("processing_time", time.time() - start),
        "error": raw.get("error"),
    }
    return schemas.normalize(AGENT_ID, candidate)
