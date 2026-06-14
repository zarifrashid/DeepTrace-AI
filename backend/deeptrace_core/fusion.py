"""
DeepTrace fusion engine.

Primary path: explainable Cross-Attention Fusion over the five normalized
forensic-agent tokens. Fallback path: the original dynamic reliability-weighted
fusion, preserved so the backend remains stable if the cross-attention layer,
optional torch dependency, or feature extraction ever fails.
"""
from __future__ import annotations

import math
from statistics import pstdev
from typing import Any, Dict, List

from .schemas import AGENT_REGISTRY

BASE_WEIGHTS = {
    "image": {
        "facial_geometry": 0.34, "lighting_physics": 0.28, "temporal_stability": 0.10,
        "audio_visual_sync": 0.00, "semantic_context": 0.28,
    },
    "video_audio": {
        "facial_geometry": 0.21, "lighting_physics": 0.17, "temporal_stability": 0.25,
        "audio_visual_sync": 0.20, "semantic_context": 0.17,
    },
    "video_noaudio": {
        "facial_geometry": 0.25, "lighting_physics": 0.20, "temporal_stability": 0.30,
        "audio_visual_sync": 0.00, "semantic_context": 0.25,
    },
}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _profile(media_type: str, has_audio: bool) -> str:
    if media_type == "image":
        return "image"
    return "video_audio" if has_audio else "video_noaudio"


def _agent_name(result: Dict[str, Any]) -> str:
    return AGENT_REGISTRY.get(result.get("agent_id"), {}).get("agent_name", str(result.get("agent_id", "unknown_agent")))


def _with_fallback_metadata(result: Dict[str, Any], error_note: str | None = None) -> Dict[str, Any]:
    """Add the new fusion metadata keys to the preserved weighted fallback."""
    weights = result.get("weights_used") or {}
    result.setdefault("attention_weights", weights.copy() if isinstance(weights, dict) else {})
    result.setdefault("fusion_backend", "weighted_fallback")
    result.setdefault("cross_modal_interactions", [])
    result.setdefault("primary_signals", [])
    result.setdefault("debug", {})
    if not isinstance(result["debug"], dict):
        result["debug"] = {}
    result["debug"].setdefault("feature_dim", 0)
    result["debug"].setdefault("usable_agents", list(weights.keys()) if isinstance(weights, dict) else [])
    result["debug"].setdefault("masked_agents", [])
    notes = result["debug"].setdefault("calibration_notes", [])
    if error_note:
        notes.append(error_note)
    return result


def _weighted_fuse_agent_results(agent_results: List[Dict[str, Any]], media_type: str,
                                 has_audio: bool, demo_mode: bool = False) -> Dict[str, Any]:
    """
    Original dynamic reliability-weighted fusion engine.

    Kept as an internal fallback. Its public schema is extended by
    _with_fallback_metadata(), but its scoring logic remains intentionally close
    to the previous project version.
    """
    profile = _profile(media_type, has_audio)
    base = BASE_WEIGHTS[profile]

    usable: List[Dict[str, Any]] = []
    missing_modalities: List[str] = []

    for r in agent_results:
        name = _agent_name(r)
        if not r.get("usable_for_fusion"):
            if r.get("verdict") == "NOT_APPLICABLE":
                missing_modalities.append(name)
            continue
        if r.get("error") is not None:
            continue
        if r.get("verdict") == "NOT_APPLICABLE":
            continue
        if r.get("model_backend") == "demo" and not demo_mode:
            continue
        usable.append(r)

    weights_used: Dict[str, float] = {}
    contributions: List[float] = []
    eff_weights: List[float] = []
    high_risk: List[str] = []
    primary_signals: List[str] = []

    for r in usable:
        name = _agent_name(r)
        base_w = base.get(name, 0.0)
        if base_w <= 0:
            continue
        conf = float(r.get("confidence", 0.0))
        unc = float(r.get("uncertainty", 1.0))
        reliability = _clamp(0.15 + 0.55 * conf + 0.30 * (1.0 - unc))
        if r.get("model_backend") == "fallback":
            reliability *= 0.80
        eff = base_w * reliability
        weights_used[name] = round(eff, 4)
        eff_weights.append(eff)
        contributions.append(float(r.get("score", 0.0)))

        if r.get("score", 0.0) >= 0.70 and conf >= 0.55:
            high_risk.append(name)
        if r.get("verdict") == "MANIPULATED":
            primary_signals.append(f"{AGENT_REGISTRY[r['agent_id']]['display_name']} flagged manipulation")

    usable_count = len(eff_weights)
    total_w = sum(eff_weights)

    if usable_count == 0 or total_w <= 0:
        return _with_fallback_metadata({
            "verdict": "UNCERTAIN",
            "fusion_score": 0.5,
            "raw_score": 0.5,
            "confidence": 0.1,
            "uncertainty": 0.9,
            "weights_used": {},
            "high_risk_agents": [],
            "usable_agent_count": 0,
            "agent_agreement": "low",
            "primary_signals": [],
            "missing_modalities": missing_modalities,
            "recommendation": "Insufficient usable forensic evidence. Independent human verification required.",
        })

    norm_weights = [w / total_w for w in eff_weights]
    raw_score = sum(s * w for s, w in zip(contributions, norm_weights))

    disagreement = pstdev(contributions) if len(contributions) > 1 else 0.0
    agreement = "high" if disagreement < 0.12 else ("medium" if disagreement < 0.25 else "low")

    mean_conf = sum(float(r.get("confidence", 0.0)) for r in usable) / len(usable)
    fused_uncertainty = _clamp(0.5 * disagreement + 0.3 * (1.0 - mean_conf)
                               + 0.2 * (1.0 if usable_count < 3 else 0.0))
    fused_confidence = _clamp(1.0 - fused_uncertainty)

    calibrated = _sigmoid(2.2 * (raw_score - 0.5))

    strong_agents = [r for r in usable
                     if r.get("score", 0.0) >= 0.70 and r.get("confidence", 0.0) >= 0.55]

    if calibrated >= 0.58:
        verdict = "MANIPULATED"
    elif len(strong_agents) >= 2 and calibrated >= 0.52:
        verdict = "MANIPULATED"
    elif calibrated <= 0.45:
        verdict = "AUTHENTIC"
    else:
        verdict = "UNCERTAIN"
    # Disagreement guard: conflicting strong agents -> never confidently authentic/manipulated.
    if agreement == "low" and 0.40 <= calibrated <= 0.70:
        verdict = "UNCERTAIN"
        fused_uncertainty = _clamp(fused_uncertainty + 0.1)
        fused_confidence = _clamp(1.0 - fused_uncertainty)

    if verdict == "MANIPULATED":
        rec = "Strong forensic indicators of manipulation. Recommend escalation and independent expert review before publication or legal use."
    elif verdict == "AUTHENTIC":
        rec = "No strong manipulation indicators detected. Routine verification still advised for high-stakes use."
    else:
        rec = "Evidence is weak or conflicting. Treat as inconclusive and verify independently."

    return _with_fallback_metadata({
        "verdict": verdict,
        "fusion_score": round(calibrated, 4),
        "raw_score": round(raw_score, 4),
        "confidence": round(fused_confidence, 4),
        "uncertainty": round(fused_uncertainty, 4),
        "weights_used": weights_used,
        "high_risk_agents": high_risk,
        "usable_agent_count": usable_count,
        "agent_agreement": agreement,
        "primary_signals": primary_signals,
        "missing_modalities": missing_modalities,
        "recommendation": rec,
    })


def fuse_agent_results(agent_results: List[Dict[str, Any]], media_type: str,
                       has_audio: bool, demo_mode: bool = False) -> Dict[str, Any]:
    """
    Public fusion entrypoint used by the orchestrator.

    It first attempts Cross-Attention Fusion. Any unexpected failure is contained
    and automatically routed to the preserved weighted fallback.
    """
    try:
        from .cross_attention_fusion import cross_attention_fuse_agent_results
        result = cross_attention_fuse_agent_results(agent_results, media_type, has_audio, demo_mode=demo_mode)
        # Guard against incomplete future model outputs.
        if not isinstance(result, dict) or "verdict" not in result or "fusion_score" not in result:
            raise RuntimeError("cross_attention_returned_incomplete_result")
        return result
    except Exception as exc:
        fallback = _weighted_fuse_agent_results(agent_results, media_type, has_audio, demo_mode=demo_mode)
        return _with_fallback_metadata(fallback, f"cross_attention_failed: {type(exc).__name__}: {exc}")
