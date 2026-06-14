"""
DeepTrace Cross-Attention Fusion tests.

Run from the project root:
    python scripts/test_cross_attention_fusion.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from deeptrace_core import fusion as fusion_mod  # noqa: E402
from deeptrace_core.schemas import ALL_AGENT_IDS  # noqa: E402


def _verdict(score: float, applicable: bool = True) -> str:
    if not applicable:
        return "NOT_APPLICABLE"
    if score > 0.65:
        return "MANIPULATED"
    if score < 0.35:
        return "AUTHENTIC"
    return "UNCERTAIN"


def agent(
    aid: str,
    score: float = 0.5,
    confidence: float = 0.75,
    uncertainty: float = 0.25,
    backend: str = "real",
    applicable: bool = True,
    status: str = "completed",
    error: Any = None,
    warnings: List[str] | None = None,
    evidence: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    usable = status == "completed" and applicable and error is None
    return {
        "agent_id": aid,
        "score": score,
        "verdict": _verdict(score, applicable),
        "confidence": confidence if usable else 0.0,
        "uncertainty": uncertainty if usable else 1.0,
        "applicable": applicable,
        "usable_for_fusion": usable,
        "status": status,
        "model_backend": backend,
        "evidence": evidence or {},
        "artifacts": {},
        "timeline": [],
        "warnings": warnings or [],
        "error": error,
    }


def make_agents(
    scores: Dict[str, float] | None = None,
    defaults: float = 0.5,
    confidence: float = 0.8,
    uncertainty: float = 0.2,
    not_applicable: set[str] | None = None,
    failed: set[str] | None = None,
    fallback: set[str] | None = None,
    warnings: Dict[str, List[str]] | None = None,
    evidence: Dict[str, Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    scores = scores or {}
    not_applicable = not_applicable or set()
    failed = failed or set()
    fallback = fallback or set()
    warnings = warnings or {}
    evidence = evidence or {}
    out = []
    for aid in ALL_AGENT_IDS:
        applicable = aid not in not_applicable
        status = "failed" if aid in failed else ("not_applicable" if not applicable else "completed")
        error = "test_failure" if aid in failed else None
        backend = "fallback" if aid in fallback else "real"
        out.append(agent(
            aid,
            scores.get(aid, defaults),
            confidence,
            uncertainty,
            backend=backend,
            applicable=applicable,
            status=status,
            error=error,
            warnings=warnings.get(aid, []),
            evidence=evidence.get(aid, {}),
        ))
    return out


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"PASS: {msg}")


def test_all_suspicious() -> None:
    fr = fusion_mod.fuse_agent_results(make_agents(defaults=0.88, confidence=0.88, uncertainty=0.10), "video", True)
    assert_true(fr["fusion_backend"].startswith("cross_attention"), "cross-attention backend active")
    assert_true(fr["fusion_score"] > 0.58, "all suspicious crosses manipulated threshold")
    assert_true(fr["verdict"] == "MANIPULATED", "all suspicious -> MANIPULATED")


def test_all_clean() -> None:
    fr = fusion_mod.fuse_agent_results(make_agents(defaults=0.12, confidence=0.86, uncertainty=0.12), "image", False)
    assert_true(fr["fusion_score"] < 0.42, "all clean crosses authentic threshold")
    assert_true(fr["verdict"] == "AUTHENTIC", "all clean -> AUTHENTIC")


def test_borderline_uncertain() -> None:
    fr = fusion_mod.fuse_agent_results(make_agents(defaults=0.51, confidence=0.7, uncertainty=0.35), "video", False)
    assert_true(0.42 <= fr["fusion_score"] <= 0.58, "borderline remains between thresholds")
    assert_true(fr["verdict"] == "UNCERTAIN", "borderline -> UNCERTAIN")


def test_temporal_audio_pair_pushes_manipulated() -> None:
    agents = make_agents(
        scores={"agent_3": 0.88, "agent_4": 0.86, "agent_1": 0.50, "agent_2": 0.50, "agent_5": 0.50},
        defaults=0.50,
        confidence=0.70,
        uncertainty=0.25,
        evidence={"agent_3": {"flickering_score": 0.9}, "agent_4": {"sync_error_seconds": 0.9}},
    )
    # Make the core pair highly reliable while keeping other agents weak/neutral.
    for r in agents:
        if r["agent_id"] in {"agent_3", "agent_4"}:
            r["confidence"] = 0.92
            r["uncertainty"] = 0.08
        else:
            r["confidence"] = 0.35
            r["uncertainty"] = 0.65
    fr = fusion_mod.fuse_agent_results(agents, "video", True)
    assert_true(fr["fusion_score"] > 0.58, "Agent 3 + Agent 4 agreement pushes score above 0.58")
    assert_true(fr["verdict"] == "MANIPULATED", "Agent 3 + Agent 4 suspicious -> MANIPULATED")
    assert_true(any(i["type"] == "temporal_audio_agreement" for i in fr["cross_modal_interactions"]), "temporal/audio interaction recorded")


def test_semantic_alone_uncertain() -> None:
    agents = make_agents(
        scores={"agent_5": 0.94},
        defaults=0.5,
        confidence=0.9,
        uncertainty=0.1,
        not_applicable={"agent_1", "agent_2", "agent_3", "agent_4"},
    )
    fr = fusion_mod.fuse_agent_results(agents, "image", False)
    assert_true(fr["verdict"] == "UNCERTAIN", "Agent 5 suspicious alone remains UNCERTAIN")
    assert_true(any(i["type"] == "semantic_only_warning" for i in fr["cross_modal_interactions"]), "semantic-only warning recorded")


def test_agent4_not_applicable() -> None:
    agents = make_agents(defaults=0.20, not_applicable={"agent_4"})
    fr = fusion_mod.fuse_agent_results(agents, "image", False)
    assert_true(fr["attention_weights"].get("audio_visual_sync", 999) == 0.0, "Agent 4 masked for image")
    assert_true(fr["verdict"] in {"AUTHENTIC", "UNCERTAIN"}, "Agent 4 not applicable causes no crash")


def test_agent3_fallback_downweighted() -> None:
    agents = make_agents(
        scores={"agent_3": 0.90, "agent_4": 0.90, "agent_1": 0.50, "agent_2": 0.50, "agent_5": 0.50},
        fallback={"agent_3"},
        confidence=0.85,
        uncertainty=0.12,
    )
    fr = fusion_mod.fuse_agent_results(agents, "video", True)
    assert_true(fr["debug"].get("reliability", {}).get("temporal_stability", 1.0) < fr["debug"].get("reliability", {}).get("audio_visual_sync", 0.0), "fallback Agent 3 reliability downweighted")


def test_failed_agent_excluded() -> None:
    fr = fusion_mod.fuse_agent_results(make_agents(defaults=0.20, failed={"agent_2"}), "image", False)
    assert_true(fr["attention_weights"].get("lighting_physics", 999) == 0.0, "failed agent excluded from attention")
    assert_true("lighting_physics" in fr["debug"].get("masked_agents", []), "failed agent visible as masked")


def test_all_failed_uncertain() -> None:
    fr = fusion_mod.fuse_agent_results(make_agents(failed=set(ALL_AGENT_IDS)), "video", True)
    assert_true(fr["verdict"] == "UNCERTAIN", "all failed -> UNCERTAIN")
    assert_true(fr["usable_agent_count"] == 0, "all failed usable count zero")


def test_strong_disagreement_uncertain() -> None:
    agents = make_agents(
        scores={"agent_1": 0.92, "agent_2": 0.10, "agent_3": 0.88, "agent_4": 0.12, "agent_5": 0.50},
        confidence=0.88,
        uncertainty=0.10,
    )
    fr = fusion_mod.fuse_agent_results(agents, "video", True)
    assert_true(fr["verdict"] == "UNCERTAIN", "strong disagreement -> UNCERTAIN")
    assert_true(fr["uncertainty"] >= 0.45, "strong disagreement raises uncertainty")




def test_ai_image_coalition_crosses_manipulated() -> None:
    agents = make_agents(
        scores={"agent_1": 0.70, "agent_2": 0.24, "agent_3": 0.82, "agent_4": 0.0, "agent_5": 0.50},
        confidence=0.58,
        uncertainty=0.42,
        fallback={"agent_1", "agent_3"},
        not_applicable={"agent_4", "agent_5"},
        warnings={"agent_2": ["low_reliability_input"]},
        evidence={
            "agent_1": {"synthetic_style_score": 0.67, "chromatic_halo_score": 0.52, "model_detector_score": 0.70},
            "agent_2": {"reliability": "low"},
            "agent_3": {"image_mode": True, "sharpness_inconsistency": 0.90},
        },
    )
    fr = fusion_mod.fuse_agent_results(agents, "image", False)
    assert_true(fr["fusion_score"] > 0.58, "AI image coalition crosses manipulated threshold")
    assert_true(fr["verdict"] == "MANIPULATED", "AI image coalition -> MANIPULATED")
    assert_true(any(i["type"] == "image_ai_generation_coalition" for i in fr["cross_modal_interactions"]), "image AI calibration interaction recorded")


def test_ai_video_coalition_crosses_manipulated() -> None:
    agents = make_agents(
        scores={"agent_1": 0.59, "agent_2": 0.25, "agent_3": 0.63, "agent_4": 0.58, "agent_5": 0.50},
        confidence=0.60,
        uncertainty=0.40,
        fallback={"agent_1", "agent_4", "agent_5"},
        warnings={"agent_2": ["low_reliability_input"]},
        evidence={
            "agent_1": {"model_detector_score": 0.55, "synthetic_style_score": 0.36},
            "agent_2": {"reliability": "low"},
            "agent_3": {"flickering_score": 0.70, "sharpness_inconsistency": 0.90},
            "agent_4": {"sync_error_seconds": 1.1, "word_count_analyzed": 10},
        },
    )
    # Keep Agent 3 reliable, make Agent 4 usable but low-confidence fallback-like.
    for r in agents:
        if r["agent_id"] == "agent_3":
            r["confidence"] = 0.72
            r["uncertainty"] = 0.28
        if r["agent_id"] == "agent_4":
            r["confidence"] = 0.30
            r["uncertainty"] = 0.70
    fr = fusion_mod.fuse_agent_results(agents, "video", True)
    assert_true(fr["fusion_score"] > 0.58, "AI video coalition crosses manipulated threshold")
    assert_true(fr["verdict"] == "MANIPULATED", "AI video coalition -> MANIPULATED")
    assert_true(any(i["type"] == "video_ai_generation_coalition" for i in fr["cross_modal_interactions"]), "video AI calibration interaction recorded")


def test_clean_video_stays_authentic_after_v2() -> None:
    agents = make_agents(
        scores={"agent_1": 0.14, "agent_2": 0.27, "agent_3": 0.36, "agent_4": 0.29, "agent_5": 0.50},
        confidence=0.72,
        uncertainty=0.28,
        not_applicable={"agent_5"},
    )
    fr = fusion_mod.fuse_agent_results(agents, "video", True)
    assert_true(fr["fusion_score"] < 0.42, "clean video remains below authentic threshold after v2 calibration")
    assert_true(fr["verdict"] == "AUTHENTIC", "clean video remains AUTHENTIC after v2 calibration")


def test_schema_keys() -> None:
    fr = fusion_mod.fuse_agent_results(make_agents(defaults=0.50), "video", False)
    required = {
        "verdict", "fusion_score", "raw_score", "confidence", "uncertainty",
        "weights_used", "attention_weights", "fusion_backend", "high_risk_agents",
        "usable_agent_count", "agent_agreement", "primary_signals",
        "cross_modal_interactions", "missing_modalities", "recommendation", "debug",
    }
    assert_true(required.issubset(fr.keys()), "output preserves old keys and adds cross-attention metadata")


def test_weighted_fallback_if_cross_attention_fails() -> None:
    import deeptrace_core.cross_attention_fusion as caf

    original = caf.cross_attention_fuse_agent_results

    def boom(*args, **kwargs):
        raise RuntimeError("forced_test_failure")

    caf.cross_attention_fuse_agent_results = boom
    try:
        fr = fusion_mod.fuse_agent_results(make_agents(defaults=0.50), "image", False)
    finally:
        caf.cross_attention_fuse_agent_results = original
    assert_true(fr["fusion_backend"] == "weighted_fallback", "weighted fallback activates if cross-attention fails")
    assert_true("attention_weights" in fr and "debug" in fr, "fallback still exposes new metadata keys")


def main() -> int:
    test_all_suspicious()
    test_all_clean()
    test_borderline_uncertain()
    test_temporal_audio_pair_pushes_manipulated()
    test_semantic_alone_uncertain()
    test_agent4_not_applicable()
    test_agent3_fallback_downweighted()
    test_failed_agent_excluded()
    test_all_failed_uncertain()
    test_strong_disagreement_uncertain()
    test_ai_image_coalition_crosses_manipulated()
    test_ai_video_coalition_crosses_manipulated()
    test_clean_video_stays_authentic_after_v2()
    test_schema_keys()
    test_weighted_fallback_if_cross_attention_fails()
    print("\nAll cross-attention fusion tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
