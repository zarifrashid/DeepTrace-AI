"""
Agent 3 adapter — Temporal Stability Inspector (Wahid).

VideoMAE (FullStackTemporalConsistencyAgent) is the PRIMARY temporal detector.
If torch/transformers/VideoMAE weights are unavailable, the agent's own base
layer (OpenCV optical-flow + SSIM flicker + Laplacian sharpness) acts as the
fallback. When the deep model did not contribute, we down-weight confidence
and raise uncertainty exactly as the integration spec requires.

For images, Agent 3 runs in single-frame sharpness mode (supporting evidence
only); fusion already assigns temporal a low weight for images.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

from deeptrace_core import schemas
from .base import AGENT_DIRS, temp_syspath

AGENT_ID = "agent_3"
_DIR = AGENT_DIRS[AGENT_ID]


def _build_timeline(evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    timeline: List[Dict[str, Any]] = []
    scan = evidence.get("localized_window_scan", {}) or {}
    for w in (scan.get("top_windows") or [])[:8]:
        if isinstance(w, dict):
            timeline.append({
                "start": w.get("start_sec", w.get("start")),
                "end": w.get("end_sec", w.get("end")),
                "score": w.get("score"),
                "label": "suspicious_window",
            })
    for pair in (evidence.get("top_frame_anomalies") or [])[:8]:
        if isinstance(pair, dict):
            timeline.append({
                "frame": pair.get("frame_index", pair.get("frame")),
                "score": pair.get("score"),
                "label": "frame_anomaly",
            })
    return timeline


def run(file_path: str, media_type: str, output_dir: str, scan_id: str,
        caption: str = "", ocr_text: str = "", demo_mode: bool = False,
        **_: Any) -> Dict[str, Any]:
    start = time.time()
    deep_available = False
    raw: Dict[str, Any]

    try:
        with temp_syspath(_DIR):
            from temporal_agent_fullstack import (  # type: ignore
                FullStackTemporalConsistencyAgent, FullStackTemporalConfig,
            )
            # Optional layers must not raise when their deps are missing.
            cfg = FullStackTemporalConfig(require_deep_model=False, require_mediapipe=False)
            agent = FullStackTemporalConsistencyAgent(cfg)
            raw = agent.analyze(file_path)
            layers = (raw.get("evidence", {}) or {}).get("full_stack_layers", {}) or {}
            deep_layer = layers.get("transformer_video_model", {}) or {}
            deep_available = bool(deep_layer.get("available")) and deep_layer.get("score") is not None
    except Exception as exc_fs:
        # Hard fallback to the lightweight base agent.
        try:
            with temp_syspath(_DIR):
                from temporal_agent import TemporalConsistencyAgent  # type: ignore
                raw = TemporalConsistencyAgent().analyze(file_path)
        except Exception as exc_base:
            return schemas.failed_result(
                AGENT_ID, f"agent3_fullstack_error: {exc_fs} | base_error: {exc_base}",
                time.time() - start,
            )

    if not isinstance(raw, dict):
        return schemas.failed_result(AGENT_ID, "agent3 returned non-dict", time.time() - start)

    evidence = raw.get("evidence", {}) or {}
    score = raw.get("score", 0.0)
    confidence = raw.get("confidence")
    uncertainty = raw.get("uncertainty")
    # base agent does not emit confidence/uncertainty -> derive
    if confidence is None:
        confidence = max(float(score), 1.0 - float(score)) * 0.8
    if uncertainty is None:
        uncertainty = 1.0 - abs(float(score) - 0.5) * 2.0

    warnings: List[str] = []
    if deep_available:
        model_backend = "real"
    else:
        # Fallback penalty per spec.
        model_backend = "fallback"
        confidence = float(confidence) * 0.65
        uncertainty = min(float(uncertainty) + 0.20, 1.0)
        warnings.append("videomae_unavailable_using_optical_flow_fallback")

    applicable = bool(raw.get("applicable", True))
    skip_reason = None
    if media_type == "image":
        warnings.append("image_mode_single_frame_sharpness_only")

    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": raw.get("verdict"),  # fullstack has none -> normalize derives it
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": applicable,
        "status": "completed" if not raw.get("error") else "failed",
        "skip_reason": skip_reason,
        "model_backend": model_backend,
        "evidence": evidence,
        "artifacts": {},
        "timeline": _build_timeline(evidence),
        "warnings": warnings,
        "processing_time": raw.get("processing_time", time.time() - start),
        "error": raw.get("error"),
    }
    return schemas.normalize(AGENT_ID, candidate)
