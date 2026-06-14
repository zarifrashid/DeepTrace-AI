"""
Feature builder for DeepTrace Cross-Attention Fusion.

The fusion layer treats each forensic agent as a modality token. This module
converts normalized agent dictionaries into a stable [5, feature_dim] feature
matrix, plus masks/metadata for explainable attention. It is deliberately safe:
missing fields, malformed evidence, failed agents, and not-applicable agents all
produce neutral tokens instead of raising KeyError.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from .fusion_calibration import clamp
from .schemas import AGENT_REGISTRY, ALL_AGENT_IDS

AGENT_ID_TO_INDEX = {aid: idx for idx, aid in enumerate(ALL_AGENT_IDS)}

CORE_FEATURE_NAMES = [
    "score",
    "confidence",
    "uncertainty",
    "applicable_flag",
    "usable_for_fusion_flag",
    "processing_time_norm",
    "completed_flag",
    "failed_flag",
    "skipped_flag",
    "not_applicable_flag",
    "model_backend_real_flag",
    "model_backend_fallback_flag",
    "model_backend_demo_flag",
    "model_backend_unavailable_flag",
    "media_type_image_flag",
    "media_type_video_flag",
    "has_audio_flag",
    "evidence_key_count_norm",
    "artifact_count_norm",
    "timeline_count_norm",
    "warning_count_norm",
    "error_present_flag",
]

AGENT_SPECIFIC_FEATURE_NAMES = [
    # Agent 1 — Facial Geometry
    "landmark_drift",
    "identity_consistency",
    "face_detected_flag",
    "anomaly_count_norm",
    # Agent 2 — Lighting Physics
    "fft_anomaly_score",
    "wavelet_irregularity",
    "illumination_inconsistency",
    "compression_warning_flag",
    "heatmap_available_flag",
    # Agent 3 — Temporal Stability
    "videomae_score",
    "optical_flow_anomaly",
    "flicker_score",
    "suspicious_frame_count_norm",
    "temporal_model_real_flag",
    "temporal_fallback_flag",
    # Agent 4 — Audio-Visual Sync
    "sync_error_norm",
    "phoneme_alignment_score",
    "audio_splicing_detected_flag",
    "transcript_available_flag",
    "no_speech_flag",
    "no_audio_flag",
    # Agent 5 — Semantic Context
    "semantic_similarity",
    "caption_mismatch_flag",
    "ocr_contradiction_flag",
    "kb_match_flag",
    "synthetic_signature_score",
    "context_warning_count_norm",
]

FEATURE_NAMES = CORE_FEATURE_NAMES + AGENT_SPECIFIC_FEATURE_NAMES


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any) -> float:
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"1", "true", "yes", "y", "available", "detected", "matched", "match"} else 0.0
    return 1.0 if bool(value) else 0.0


def _is_truthy_text(value: Any, positives: Iterable[str]) -> float:
    text = str(value or "").strip().lower()
    return 1.0 if any(p in text for p in positives) else 0.0


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _first_number(container: Dict[str, Any], keys: Iterable[str], default: float = 0.0) -> float:
    for key in keys:
        if key in container:
            return _safe_float(container.get(key), default)
    return default


def _nested_first_number(container: Dict[str, Any], paths: Iterable[Tuple[str, ...]], default: float = 0.0) -> float:
    for path in paths:
        cur: Any = container
        ok = True
        for part in path:
            if isinstance(cur, dict) and part in cur:
                cur = cur.get(part)
            else:
                ok = False
                break
        if ok:
            return _safe_float(cur, default)
    return default


def _contains_warning(warnings: List[Any], evidence: Dict[str, Any], words: Iterable[str]) -> float:
    text = " ".join(str(x).lower() for x in warnings)
    text += " " + " ".join(str(v).lower() for v in evidence.values() if isinstance(v, (str, int, float, bool)))
    return 1.0 if any(w in text for w in words) else 0.0


def _agent_display_name(agent_id: str) -> str:
    return AGENT_REGISTRY.get(agent_id, {}).get("display_name", agent_id)


def _media_profile(media_type: str, has_audio: bool) -> str:
    if media_type == "image":
        return "image"
    return "video_audio" if has_audio else "video_noaudio"


def _build_agent_specific_features(agent_id: str, result: Dict[str, Any], evidence: Dict[str, Any], artifacts: Dict[str, Any], warnings: List[Any]) -> List[float]:
    values = [0.0] * len(AGENT_SPECIFIC_FEATURE_NAMES)

    def set_value(name: str, value: float) -> None:
        idx = AGENT_SPECIFIC_FEATURE_NAMES.index(name)
        values[idx] = clamp(value)

    if agent_id == "agent_1":
        drift = _first_number(evidence, ["landmark_drift", "identity_drift", "identity_drift_score", "temporal_bbox_instability"], 0.0)
        identity = _first_number(evidence, ["identity_consistency", "identity_consistency_score", "inner_outer_face_consistency"], 0.0)
        face_count = _safe_float(evidence.get("face_count"), 0.0)
        anomaly_count = 0.0
        for key in ("eye_ratio_anomaly", "lip_alignment_anomaly", "jawline_asymmetry", "face_boundary_score", "synthetic_style_score", "chromatic_halo_score"):
            anomaly_count += 1.0 if _safe_float(evidence.get(key), 0.0) >= 0.55 else 0.0
        set_value("landmark_drift", drift)
        set_value("identity_consistency", identity)
        set_value("face_detected_flag", 1.0 if face_count > 0 else 0.0)
        set_value("anomaly_count_norm", min(anomaly_count / 8.0, 1.0))

    elif agent_id == "agent_2":
        set_value("fft_anomaly_score", _first_number(evidence, ["fft_anomaly_score", "frequency_anomaly_score"], 0.0))
        set_value("wavelet_irregularity", _first_number(evidence, ["wavelet_irregularity", "wavelet_score"], 0.0))
        set_value("illumination_inconsistency", _first_number(evidence, ["illumination_inconsistency", "lighting_mismatch", "lighting_inconsistency"], 0.0))
        set_value("compression_warning_flag", _contains_warning(warnings, evidence, ["compression", "compressed", "jpeg", "low_reliability"]))
        set_value("heatmap_available_flag", 1.0 if artifacts.get("heatmap") or artifacts.get("heatmap_path") or any("heatmap" in str(k).lower() for k in artifacts.keys()) else 0.0)

    elif agent_id == "agent_3":
        videomae = _nested_first_number(evidence, [
            ("videomae_score",),
            ("deep_model_score",),
            ("full_stack_layers", "deep_temporal", "score"),
            ("full_stack_layers", "videomae", "score"),
            ("full_stack_layers", "deep_model", "score"),
        ], 0.0)
        optical_flow = _first_number(evidence, ["optical_flow_anomaly", "flow_anomaly", "optical_flow_score"], 0.0)
        flicker = _first_number(evidence, ["flicker_score", "flickering_score", "temporal_flicker_score"], 0.0)
        suspicious = evidence.get("suspicious_frames")
        suspicious_count = len(suspicious) if isinstance(suspicious, list) else _safe_float(evidence.get("suspicious_frame_count"), 0.0)
        backend = str(result.get("model_backend") or "").lower()
        set_value("videomae_score", videomae)
        set_value("optical_flow_anomaly", optical_flow)
        set_value("flicker_score", flicker)
        set_value("suspicious_frame_count_norm", min(float(suspicious_count) / 30.0, 1.0))
        set_value("temporal_model_real_flag", 1.0 if backend == "real" else 0.0)
        set_value("temporal_fallback_flag", 1.0 if backend == "fallback" or _is_truthy_text(evidence.get("method"), ["fallback", "heuristic"]) else 0.0)

    elif agent_id == "agent_4":
        sync_error = abs(_first_number(evidence, ["sync_error", "sync_error_seconds", "estimated_offset_seconds"], 0.0))
        phoneme_alignment_keys = ["phoneme_alignment_score", "timeline_correlation_score", "sync_probability_percent"]
        phoneme_alignment = _first_number(evidence, phoneme_alignment_keys, 0.0)
        matched_key = next((key for key in phoneme_alignment_keys if key in evidence), None)
        if matched_key == "sync_probability_percent":
            phoneme_alignment = phoneme_alignment / 100.0
        transcript = evidence.get("transcript") or evidence.get("transcription") or evidence.get("text") or evidence.get("ocr_text")
        word_count = _safe_float(evidence.get("word_count_analyzed"), 0.0)
        set_value("sync_error_norm", min(sync_error / 1.5, 1.0))
        set_value("phoneme_alignment_score", phoneme_alignment)
        set_value("audio_splicing_detected_flag", 1.0 if _safe_float(evidence.get("audio_splice_score"), 0.0) >= 0.55 or _safe_bool(evidence.get("audio_splicing_detected")) else 0.0)
        set_value("transcript_available_flag", 1.0 if transcript or word_count > 0 else 0.0)
        set_value("no_speech_flag", _contains_warning(warnings, evidence, ["no speech", "no_speech", "speech not detected"]))
        set_value("no_audio_flag", _contains_warning(warnings, evidence, ["no audio", "no_audio", "audio missing", "missing audio"]))

    elif agent_id == "agent_5":
        sbert = _as_dict(evidence.get("sbert_match"))
        sub_scores = _as_dict(evidence.get("sub_scores"))
        semantic_similarity = _first_number(evidence, ["semantic_similarity", "clip_similarity", "similarity"], -1.0)
        if semantic_similarity < 0.0:
            semantic_similarity = _first_number(sbert, ["similarity", "score"], -1.0)
        if semantic_similarity < 0.0:
            semantic_similarity = _first_number(sub_scores, ["semantic_similarity", "caption_similarity", "clip_similarity"], 0.0)
        context_flags = _as_list(evidence.get("context_flags"))
        context_text = " ".join(str(x).lower() for x in context_flags)
        explanations = " ".join(str(x).lower() for x in _as_list(evidence.get("explanations")))
        set_value("semantic_similarity", semantic_similarity)
        set_value("caption_mismatch_flag", 1.0 if "caption" in context_text and ("mismatch" in context_text or "contradict" in context_text) else 0.0)
        set_value("ocr_contradiction_flag", 1.0 if "ocr" in context_text and ("contradiction" in context_text or "mismatch" in context_text) else (1.0 if "ocr contradiction" in explanations else 0.0))
        set_value("kb_match_flag", 1.0 if _safe_bool(evidence.get("kb_match")) or _safe_bool(_as_dict(evidence.get("provenance")).get("kb_match")) else 0.0)
        set_value("synthetic_signature_score", _first_number(evidence, ["synthetic_signature_score"], _first_number(sub_scores, ["synthetic_signature_score"], 0.0)))
        set_value("context_warning_count_norm", min((len(context_flags) + len(_as_list(evidence.get("explanations")))) / 10.0, 1.0))

    return values


def build_fusion_features(agent_results: List[Dict[str, Any]], media_type: str, has_audio: bool, demo_mode: bool = False) -> Dict[str, Any]:
    """Build five stable modality tokens from normalized agent outputs."""
    by_id: Dict[str, Dict[str, Any]] = {str(r.get("agent_id")): r for r in agent_results if isinstance(r, dict)}
    profile = _media_profile(media_type, has_audio)

    tokens: List[List[float]] = []
    token_meta: List[Dict[str, Any]] = []
    usable_mask: List[bool] = []
    usable_agents: List[str] = []
    masked_agents: List[str] = []
    missing_modalities: List[str] = []

    for agent_id in ALL_AGENT_IDS:
        r = by_id.get(agent_id) or {"agent_id": agent_id, "score": 0.5, "confidence": 0.0, "uncertainty": 1.0, "status": "failed", "error": "missing_agent_result"}
        reg = AGENT_REGISTRY.get(agent_id, {})
        name = reg.get("agent_name", agent_id)
        display = reg.get("display_name", agent_id)

        evidence = _as_dict(r.get("evidence"))
        artifacts = _as_dict(r.get("artifacts"))
        timeline = _as_list(r.get("timeline"))
        warnings = _as_list(r.get("warnings"))
        status = str(r.get("status") or "").lower()
        backend = str(r.get("model_backend") or "unavailable").lower()
        error_present = r.get("error") is not None
        applicable = bool(r.get("applicable", True))
        not_applicable = (not applicable) or str(r.get("verdict") or "").upper() == "NOT_APPLICABLE" or status == "not_applicable"

        expected_by_media = not (agent_id == "agent_4" and profile in {"image", "video_noaudio"})
        usable = bool(r.get("usable_for_fusion")) and not error_present and not not_applicable and status == "completed"
        if backend == "demo" and not demo_mode:
            usable = False
        if not expected_by_media:
            usable = False

        if usable:
            usable_agents.append(name)
        else:
            masked_agents.append(name)
            if not_applicable or not expected_by_media:
                missing_modalities.append(name)

        score = clamp(_safe_float(r.get("score"), 0.5)) if usable else 0.5
        confidence = clamp(_safe_float(r.get("confidence"), 0.0)) if usable else 0.0
        uncertainty = clamp(_safe_float(r.get("uncertainty"), 1.0)) if usable else 1.0
        warning_count = len(warnings)

        core = [
            score,
            confidence,
            uncertainty,
            1.0 if applicable else 0.0,
            1.0 if usable else 0.0,
            min(max(_safe_float(r.get("processing_time"), 0.0), 0.0) / 60.0, 1.0),
            1.0 if status == "completed" else 0.0,
            1.0 if status == "failed" or error_present else 0.0,
            1.0 if status == "skipped" else 0.0,
            1.0 if not_applicable else 0.0,
            1.0 if backend == "real" else 0.0,
            1.0 if backend == "fallback" else 0.0,
            1.0 if backend == "demo" else 0.0,
            1.0 if backend == "unavailable" else 0.0,
            1.0 if media_type == "image" else 0.0,
            1.0 if media_type == "video" else 0.0,
            1.0 if has_audio else 0.0,
            min(len(evidence) / 30.0, 1.0),
            min(len(artifacts) / 10.0, 1.0),
            min(len(timeline) / 30.0, 1.0),
            min(warning_count / 10.0, 1.0),
            1.0 if error_present else 0.0,
        ]
        specific = _build_agent_specific_features(agent_id, r, evidence, artifacts, warnings)
        token = [clamp(v) for v in core + specific]
        tokens.append(token)
        usable_mask.append(usable)
        token_meta.append({
            "agent_id": agent_id,
            "agent_name": name,
            "display_name": display,
            "score": score,
            "original_score": clamp(_safe_float(r.get("score"), 0.5)),
            "confidence": confidence,
            "uncertainty": uncertainty,
            "usable": usable,
            "expected_by_media": expected_by_media,
            "applicable": applicable,
            "status": status or "unknown",
            "model_backend": backend,
            "warning_count": warning_count,
            "error_present": error_present,
            "not_applicable": not_applicable,
            "evidence_key_count": len(evidence),
            "artifact_count": len(artifacts),
            "timeline_count": len(timeline),
            "raw": r,
        })

    return {
        "tokens": tokens,
        "feature_names": FEATURE_NAMES,
        "feature_dim": len(FEATURE_NAMES),
        "token_meta": token_meta,
        "usable_mask": usable_mask,
        "usable_agents": usable_agents,
        "masked_agents": masked_agents,
        "missing_modalities": sorted(set(missing_modalities)),
        "media_profile": profile,
    }
