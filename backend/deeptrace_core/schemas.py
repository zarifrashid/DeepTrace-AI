"""
DeepTrace AI — Normalized agent output schema + validation.

This module is intentionally dependency-free (pure stdlib) so the whole
integration layer can run and be tested even on a machine where pydantic /
fastapi / torch are not installed. If you want pydantic models as well, you can
layer them on top of `normalize()` — but normalization here is the single
source of truth that fusion and the API both rely on.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Canonical agent registry
# ---------------------------------------------------------------------------
VERDICTS = ("AUTHENTIC", "MANIPULATED", "UNCERTAIN", "NOT_APPLICABLE")
MODEL_BACKENDS = ("real", "fallback", "demo", "unavailable")
STATUSES = ("completed", "failed", "skipped", "not_applicable", "running", "pending")

AGENT_REGISTRY: Dict[str, Dict[str, str]] = {
    "agent_1": {"agent_name": "facial_geometry",   "display_name": "Facial Geometry Inspector",   "member": "Talha"},
    "agent_2": {"agent_name": "lighting_physics",  "display_name": "Lighting Physics Inspector",  "member": "Farhan"},
    "agent_3": {"agent_name": "temporal_stability","display_name": "Temporal Stability Inspector","member": "Wahid"},
    "agent_4": {"agent_name": "audio_visual_sync", "display_name": "Audio-Visual Sync Inspector", "member": "Neloy"},
    "agent_5": {"agent_name": "semantic_context",  "display_name": "Semantic Context Inspector",  "member": "Zarif"},
}
ALL_AGENT_IDS = tuple(AGENT_REGISTRY.keys())

# Map every label any agent might emit -> a canonical "direction".
# We deliberately DO NOT trust agent-native verdict strings for the final
# label: the canonical verdict is recomputed from the (validated) score so the
# whole system speaks one language. The map below is only used to detect when an
# agent self-reported NOT_APPLICABLE or a clearly authentic/suspicious call.
_LABEL_DIRECTION = {
    "AUTHENTIC": "authentic", "REAL": "authentic", "LOW_RISK": "authentic",
    "LOW_SUSPICION": "authentic", "low_suspicion": "authentic", "GENUINE": "authentic",
    "MANIPULATED": "manipulated", "FAKE": "manipulated", "DEEPFAKE": "manipulated",
    "HIGH_RISK": "manipulated", "SUSPICIOUS": "manipulated", "high_suspicion": "manipulated",
    "UNCERTAIN": "uncertain", "moderate_suspicion": "uncertain", "UNKNOWN": "uncertain",
    "NOT_APPLICABLE": "not_applicable", "unknown": "uncertain",
}


def _clamp01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return max(0.0, min(1.0, v))


def blank_result(agent_id: str) -> Dict[str, Any]:
    """A schema-complete result with safe neutral defaults."""
    meta = AGENT_REGISTRY[agent_id]
    return {
        "agent_id": agent_id,
        "agent_name": meta["agent_name"],
        "display_name": meta["display_name"],
        "member": meta["member"],
        "score": 0.0,
        "verdict": "UNCERTAIN",
        "confidence": 0.0,
        "uncertainty": 1.0,
        "applicable": True,
        "usable_for_fusion": False,
        "status": "pending",
        "skip_reason": None,
        "model_backend": "unavailable",
        "evidence": {},
        "artifacts": {},
        "timeline": [],
        "warnings": [],
        "raw_output_path": None,
        "processing_time": 0.0,
        "error": None,
    }


def verdict_from_score(score: float, applicable: bool, suspicious_evidence: bool) -> str:
    """The single canonical verdict rule used across DeepTrace."""
    if not applicable:
        return "NOT_APPLICABLE"
    if score >= 0.67 and suspicious_evidence:
        return "MANIPULATED"
    if score <= 0.33 and not suspicious_evidence:
        return "AUTHENTIC"
    return "UNCERTAIN"


def not_applicable_result(agent_id: str, reason: str) -> Dict[str, Any]:
    r = blank_result(agent_id)
    r.update({
        "verdict": "NOT_APPLICABLE",
        "applicable": False,
        "usable_for_fusion": False,
        "status": "not_applicable",
        "skip_reason": reason,
        "confidence": 0.0,
        "uncertainty": 0.0,
        "model_backend": "unavailable",
    })
    return r


def failed_result(agent_id: str, error: str, processing_time: float = 0.0,
                  warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    r = blank_result(agent_id)
    r.update({
        "verdict": "UNCERTAIN",
        "score": 0.0,
        "confidence": 0.0,
        "uncertainty": 1.0,
        "applicable": True,
        "usable_for_fusion": False,
        "status": "failed",
        "model_backend": "unavailable",
        "error": str(error)[:600],
        "processing_time": float(processing_time or 0.0),
        "warnings": warnings or [],
    })
    return r


def normalize(agent_id: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Coerce an adapter's (already-mostly-normalized) dict into the strict
    DeepTrace schema and recompute the canonical verdict + usability flags.

    This is forgiving: missing fields are repaired from defaults. It NEVER
    raises — a malformed input becomes a clean `failed` result instead.
    """
    try:
        base = blank_result(agent_id)
        if not isinstance(raw, dict):
            return failed_result(agent_id, f"adapter returned non-dict: {type(raw).__name__}")

        # carry through known keys
        for k in base:
            if k in raw and raw[k] is not None:
                base[k] = raw[k]

        # numeric clamps
        base["score"] = _clamp01(base.get("score"), 0.0)
        base["confidence"] = _clamp01(base.get("confidence"), 0.0)
        base["uncertainty"] = _clamp01(base.get("uncertainty"), 1.0)
        try:
            base["processing_time"] = float(base.get("processing_time") or 0.0)
        except (TypeError, ValueError):
            base["processing_time"] = 0.0

        # type guards
        if not isinstance(base.get("evidence"), dict):
            base["evidence"] = {}
        if not isinstance(base.get("artifacts"), dict):
            base["artifacts"] = {}
        if not isinstance(base.get("timeline"), list):
            base["timeline"] = []
        if not isinstance(base.get("warnings"), list):
            base["warnings"] = []

        error = base.get("error")
        applicable = bool(base.get("applicable", True))

        # An agent that "failed safely" with score==0.5 must be treated as
        # UNKNOWN, never as a real suspicious score (per integration rules).
        native_verdict = str(raw.get("verdict") or "").strip()
        direction = _LABEL_DIRECTION.get(native_verdict, _LABEL_DIRECTION.get(native_verdict.upper(), None))

        if direction == "not_applicable":
            applicable = False

        if error:
            # Soft-fail: keep visible, exclude from fusion.
            base["status"] = base.get("status") if base.get("status") in ("failed",) else "failed"
            base["usable_for_fusion"] = False
            if base["verdict"] not in VERDICTS:
                base["verdict"] = "UNCERTAIN"
            base["applicable"] = applicable
            return base

        # suspicious-evidence gate: require either a meaningful score OR an
        # explicit manipulated direction so a single weak cue can't flip AUTH->MANIP.
        suspicious_evidence = (base["score"] >= 0.55) or (direction == "manipulated" and base["score"] >= 0.5)

        if not applicable:
            base.update({
                "verdict": "NOT_APPLICABLE",
                "applicable": False,
                "usable_for_fusion": False,
                "status": base.get("status") if base.get("status") in ("not_applicable", "skipped") else "not_applicable",
            })
            return base

        base["verdict"] = verdict_from_score(base["score"], applicable, suspicious_evidence)
        base["applicable"] = True
        if base.get("status") not in STATUSES or base.get("status") in ("pending", "running"):
            base["status"] = "completed"
        if base.get("model_backend") not in MODEL_BACKENDS:
            base["model_backend"] = "real"

        # usability for fusion
        usable = (
            base["status"] == "completed"
            and base["applicable"]
            and base["error"] is None
            and base["verdict"] != "NOT_APPLICABLE"
        )
        # demo backend only fuses in demo mode (decided at fusion layer); here keep flag honest.
        base["usable_for_fusion"] = bool(usable)
        return base
    except Exception as exc:  # absolute last-resort guard
        return failed_result(agent_id, f"normalization_error: {exc}")


def validate(result: Dict[str, Any]) -> List[str]:
    """Return a list of validation problems (empty == valid)."""
    problems: List[str] = []
    for f in ("agent_id", "verdict", "score", "confidence", "uncertainty"):
        if f not in result:
            problems.append(f"missing field: {f}")
    if result.get("verdict") not in VERDICTS:
        problems.append(f"bad verdict: {result.get('verdict')}")
    for f in ("score", "confidence", "uncertainty"):
        v = result.get(f)
        if not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0):
            problems.append(f"{f} out of [0,1]: {v}")
    if not result.get("applicable", True) and result.get("usable_for_fusion"):
        problems.append("usable_for_fusion must be False when applicable is False")
    if result.get("error") and result.get("usable_for_fusion"):
        problems.append("usable_for_fusion must be False when error is set")
    return problems
