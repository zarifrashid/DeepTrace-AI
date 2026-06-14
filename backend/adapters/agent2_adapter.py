"""
Agent 2 adapter — Lighting Physics Inspector (Farhan).

Direct import of `agent2.Agent2LightingPhysics`. Returns a pydantic-style
object with `.to_dict()`. Dependency-light; preserves heatmap / FFT / overlay
/ reference-frame artifacts.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

from deeptrace_core import schemas
from deeptrace_core.artifact_utils import publish_artifact_map
from .base import AGENT_DIRS, temp_syspath

AGENT_ID = "agent_2"
_DIR = AGENT_DIRS[AGENT_ID]


def run(file_path: str, media_type: str, output_dir: str, scan_id: str,
        caption: str = "", ocr_text: str = "", demo_mode: bool = False,
        **_: Any) -> Dict[str, Any]:
    start = time.time()
    try:
        with temp_syspath(_DIR, _DIR / "src"):
            from agent2 import Agent2LightingPhysics  # type: ignore
            result_obj = Agent2LightingPhysics(max_frames=12).analyze(file_path, output_dir=output_dir)
            raw = result_obj.to_dict() if hasattr(result_obj, "to_dict") else dict(result_obj)
    except Exception as exc:
        return schemas.failed_result(AGENT_ID, f"agent2_import_or_run_error: {exc}", time.time() - start)

    artifacts = publish_artifact_map(scan_id, "agent2", raw.get("artifacts", {}) or {})

    evidence = raw.get("evidence", {}) or {}
    reliability = str(evidence.get("reliability", "")).lower()
    warnings = []
    if reliability == "low":
        warnings.append("low_reliability_input (compression/blur may reduce confidence)")

    model_backend = "real" if not raw.get("error") else "unavailable"

    candidate = {
        "agent_id": AGENT_ID,
        "score": raw.get("score", 0.0),
        "verdict": raw.get("verdict"),
        "confidence": raw.get("confidence", 0.0),
        "uncertainty": raw.get("uncertainty", 1.0),
        "applicable": bool(raw.get("applicable", True)),
        "status": "completed" if not raw.get("error") else "failed",
        "model_backend": model_backend,
        "evidence": evidence,
        "artifacts": artifacts,
        "warnings": warnings,
        "raw_output_path": str(Path(output_dir) / "result.json"),
        "processing_time": raw.get("processing_time", time.time() - start),
        "error": raw.get("error"),
    }
    return schemas.normalize(AGENT_ID, candidate)
