"""
DeepTrace real Cross-Attention Fusion layer.

There are three runtime modes:
  1) trained PyTorch CrossAttentionFusionNet, only when weights are present;
  2) deterministic cross-attention heuristic, the safe default;
  3) weighted fallback handled by backend/deeptrace_core/fusion.py.

The deterministic path is intentionally not a naive average: each forensic agent
is a modality token, attention is computed from reliability, media priors,
evidence strength, and cross-modal interactions, then uncertainty is adjusted
for disagreement, missing/failed modalities, fallback backends, and agreement.
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import pstdev
from typing import Any, Dict, List, Optional, Tuple

from .fusion_calibration import (
    AUTHENTIC_THRESHOLD,
    MANIPULATED_THRESHOLD,
    agreement_from_disagreement,
    calibrate_score,
    clamp,
    round4,
    verdict_from_fusion_score,
)
from .fusion_features import AGENT_ID_TO_INDEX, build_fusion_features
from .schemas import AGENT_REGISTRY, ALL_AGENT_IDS

MODEL_PATH = Path(__file__).resolve().parent / "fusion_models" / "cross_attention_fusion.pt"
EPS = 1e-8

MEDIA_PRIORS = {
    "image": {
        "agent_1": 1.00,
        "agent_2": 0.95,
        "agent_3": 0.35,
        "agent_4": 0.00,
        "agent_5": 0.90,
    },
    "video_noaudio": {
        "agent_1": 0.75,
        "agent_2": 0.70,
        "agent_3": 1.00,
        "agent_4": 0.00,
        "agent_5": 0.80,
    },
    "video_audio": {
        "agent_1": 0.75,
        "agent_2": 0.70,
        "agent_3": 1.00,
        "agent_4": 0.95,
        "agent_5": 0.70,
    },
}


def _try_import_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        return torch, nn
    except Exception:
        return None, None


torch, nn = _try_import_torch()


if nn is not None:
    class CrossAttentionFusionNet(nn.Module):  # type: ignore[misc]
        """CPU-friendly multimodal fusion model with an explainable query token."""

        def __init__(
            self,
            feature_dim: int,
            num_agents: int = 5,
            hidden_dim: int = 64,
            num_heads: int = 4,
            num_layers: int = 2,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.feature_dim = int(feature_dim)
            self.num_agents = int(num_agents)
            self.hidden_dim = int(hidden_dim)
            self.input_projection = nn.Linear(feature_dim, hidden_dim)
            self.agent_embedding = nn.Parameter(torch.zeros(1, num_agents, hidden_dim))
            self.fusion_query = nn.Parameter(torch.zeros(1, 1, hidden_dim))

            self.self_attn_layers = nn.ModuleList([
                nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
                for _ in range(num_layers)
            ])
            self.self_attn_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
            self.ff_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
                for _ in range(num_layers)
            ])
            self.ff_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
            self.query_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.0, batch_first=True)
            self.score_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
            self.confidence_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
            self.uncertainty_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

        def forward(self, features, usable_mask=None):
            x = self.input_projection(features) + self.agent_embedding[:, : features.shape[1], :]
            key_padding_mask = None
            if usable_mask is not None:
                key_padding_mask = ~usable_mask.bool()

            for attn, attn_norm, ff, ff_norm in zip(self.self_attn_layers, self.self_attn_norms, self.ff_layers, self.ff_norms):
                attn_out, _ = attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
                x = attn_norm(x + attn_out)
                x = ff_norm(x + ff(x))

            q = self.fusion_query.expand(features.shape[0], -1, -1)
            fused, weights = self.query_attention(
                q,
                x,
                x,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=True,
            )
            h = fused[:, 0, :]
            return {
                "score": torch.sigmoid(self.score_head(h)).squeeze(-1),
                "confidence": torch.sigmoid(self.confidence_head(h)).squeeze(-1),
                "uncertainty": torch.sigmoid(self.uncertainty_head(h)).squeeze(-1),
                "attention": weights[:, 0, :],
            }
else:
    CrossAttentionFusionNet = None  # type: ignore


def _softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(max(-60.0, min(60.0, x - m))) for x in logits]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(logits)] * len(logits)
    return [x / total for x in exps]


def _media_prior(agent_id: str, media_profile: str) -> float:
    return MEDIA_PRIORS.get(media_profile, MEDIA_PRIORS["image"]).get(agent_id, 0.0)


def _is_suspicious(meta: Dict[str, Any], threshold: float = 0.58) -> bool:
    return bool(meta.get("usable")) and float(meta.get("score", 0.5)) >= threshold and float(meta.get("confidence", 0.0)) >= 0.45


def _is_clean(meta: Dict[str, Any], threshold: float = 0.42) -> bool:
    return bool(meta.get("usable")) and float(meta.get("score", 0.5)) <= threshold and float(meta.get("confidence", 0.0)) >= 0.45


def _pair_strength(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ea = abs(float(a.get("score", 0.5)) - 0.5) * float(a.get("confidence", 0.0))
    eb = abs(float(b.get("score", 0.5)) - 0.5) * float(b.get("confidence", 0.0))
    return clamp(min(ea, eb) * 2.0)


def _add_interaction(
    interactions: List[Dict[str, Any]],
    bonuses: Dict[str, float],
    a: Dict[str, Any],
    b: Dict[str, Any],
    type_name: str,
    effect: str,
    scale: float,
) -> None:
    strength = _pair_strength(a, b)
    if strength <= 0.01:
        return
    bonuses[a["agent_id"]] = bonuses.get(a["agent_id"], 0.0) + scale * strength
    bonuses[b["agent_id"]] = bonuses.get(b["agent_id"], 0.0) + scale * strength
    interactions.append({
        "type": type_name,
        "agents": [a["agent_id"], b["agent_id"]],
        "effect": effect,
        "strength": round(strength, 4),
    })


def _interaction_analysis(feature_bundle: Dict[str, Any]) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[str], List[str]]:
    meta_by_id = {m["agent_id"]: m for m in feature_bundle["token_meta"]}
    bonuses: Dict[str, float] = {aid: 0.0 for aid in ALL_AGENT_IDS}
    interactions: List[Dict[str, Any]] = []
    primary_signals: List[str] = []
    high_risk_agents: List[str] = []

    for aid, m in meta_by_id.items():
        if not m.get("usable"):
            continue
        display = AGENT_REGISTRY[aid]["display_name"]
        score = float(m.get("score", 0.5))
        conf = float(m.get("confidence", 0.0))
        if score >= 0.70 and conf >= 0.55:
            high_risk_agents.append(AGENT_REGISTRY[aid]["agent_name"])
            primary_signals.append(f"{display} produced a high-risk forensic score")
        elif score >= 0.58 and conf >= 0.45:
            primary_signals.append(f"{display} flagged suspicious evidence")
        elif score <= 0.42 and conf >= 0.55:
            primary_signals.append(f"{display} supported authenticity")

    if _is_suspicious(_agent(meta_by_id, "agent_1")) and _is_suspicious(_agent(meta_by_id, "agent_3")):
        _add_interaction(
            interactions, bonuses, _agent(meta_by_id, "agent_1"), _agent(meta_by_id, "agent_3"),
            "facial_temporal_agreement", "facial geometry anomaly plus temporal instability increased manipulation confidence", 0.75,
        )
    if _is_suspicious(_agent(meta_by_id, "agent_2")) and _is_suspicious(_agent(meta_by_id, "agent_3")):
        _add_interaction(
            interactions, bonuses, _agent(meta_by_id, "agent_2"), _agent(meta_by_id, "agent_3"),
            "lighting_temporal_agreement", "lighting/frequency anomaly plus temporal flicker supported synthetic or composited video", 0.65,
        )
    if _is_suspicious(_agent(meta_by_id, "agent_3")) and _is_suspicious(_agent(meta_by_id, "agent_4")):
        _add_interaction(
            interactions, bonuses, _agent(meta_by_id, "agent_3"), _agent(meta_by_id, "agent_4"),
            "temporal_audio_agreement", "temporal instability plus audio-visual desync increased talking-head manipulation confidence", 0.95,
        )
    if _is_suspicious(_agent(meta_by_id, "agent_1")) and _is_suspicious(_agent(meta_by_id, "agent_2")):
        _add_interaction(
            interactions, bonuses, _agent(meta_by_id, "agent_1"), _agent(meta_by_id, "agent_2"),
            "facial_lighting_agreement", "facial abnormality plus lighting/frequency inconsistency supported visual manipulation", 0.60,
        )

    # Semantic context alone should warn, not dominate visual deepfake verdict.
    if _is_suspicious(_agent(meta_by_id, "agent_5")):
        other_suspicious = any(_is_suspicious(_agent(meta_by_id, aid)) for aid in ("agent_1", "agent_2", "agent_3", "agent_4"))
        if not other_suspicious:
            bonuses["agent_5"] -= 0.55
            interactions.append({
                "type": "semantic_only_warning",
                "agents": ["agent_5"],
                "effect": "semantic/context mismatch alone is treated as an uncertainty warning, not enough for a visual deepfake verdict",
                "strength": round(abs(float(_agent(meta_by_id, "agent_5").get("score", 0.5)) - 0.5), 4),
            })

    # Compression-sensitive Agent 2 alone should avoid overclaiming.
    if _is_suspicious(_agent(meta_by_id, "agent_2")):
        other_suspicious = any(_is_suspicious(_agent(meta_by_id, aid)) for aid in ("agent_1", "agent_3", "agent_4", "agent_5"))
        if not other_suspicious and int(_agent(meta_by_id, "agent_2").get("warning_count", 0)) > 0:
            bonuses["agent_2"] -= 0.35
            interactions.append({
                "type": "compression_sensitive_lighting_warning",
                "agents": ["agent_2"],
                "effect": "lighting/frequency anomaly appeared alone with compression warnings, so uncertainty was increased",
                "strength": 0.5,
            })

    # Missing modality notes, not score penalties for media where the modality is not expected.
    if not _agent(meta_by_id, "agent_4").get("expected_by_media"):
        interactions.append({
            "type": "audio_modality_not_expected",
            "agents": ["agent_4"],
            "effect": "audio-visual sync was masked because the input is an image or a video without audio",
            "strength": 1.0,
        })

    if _agent(meta_by_id, "agent_1").get("usable") and _agent(meta_by_id, "agent_1").get("raw", {}).get("evidence", {}).get("face_count", 0) in (0, None):
        interactions.append({
            "type": "face_evidence_unavailable",
            "agents": ["agent_1"],
            "effect": "facial evidence was weak or unavailable; authenticity must not be inferred from missing face evidence",
            "strength": 0.5,
        })

    return bonuses, interactions, primary_signals, high_risk_agents


def _calc_reliability(meta: Dict[str, Any], demo_mode: bool) -> float:
    if not meta.get("usable"):
        return 0.0
    conf = float(meta.get("confidence", 0.0))
    unc = float(meta.get("uncertainty", 1.0))
    reliability = 0.15 + 0.55 * conf + 0.30 * (1.0 - unc)
    backend = str(meta.get("model_backend") or "").lower()
    if backend == "fallback":
        reliability *= 0.80
    if backend == "demo" and not demo_mode:
        reliability *= 0.20
    warning_count = int(meta.get("warning_count", 0))
    if warning_count:
        reliability *= max(0.70, 1.0 - 0.05 * warning_count)
    if meta.get("error_present") or meta.get("not_applicable"):
        reliability = 0.0
    return clamp(reliability)


def _evidence(meta: Dict[str, Any]) -> Dict[str, Any]:
    raw = meta.get("raw") if isinstance(meta, dict) else {}
    evidence = raw.get("evidence") if isinstance(raw, dict) else {}
    return evidence if isinstance(evidence, dict) else {}


def _num_from_evidence(meta: Dict[str, Any], *keys: str, default: float = 0.0) -> float:
    ev = _evidence(meta)
    for key in keys:
        if key in ev:
            try:
                return float(ev.get(key) or 0.0)
            except (TypeError, ValueError):
                return default
    return default


def _nested_num(meta: Dict[str, Any], path: Tuple[str, ...], default: float = 0.0) -> float:
    cur: Any = _evidence(meta)
    try:
        for part in path:
            if not isinstance(cur, dict):
                return default
            cur = cur.get(part)
        return float(cur or 0.0)
    except (TypeError, ValueError):
        return default


def _evidence_text(meta: Dict[str, Any]) -> str:
    ev = _evidence(meta)
    chunks: List[str] = []
    for key in ("dominant_artifacts", "notes", "method", "reliability"):
        value = ev.get(key)
        if isinstance(value, list):
            chunks.extend(str(x) for x in value)
        else:
            chunks.append(str(value or ""))
    raw = meta.get("raw") if isinstance(meta, dict) else {}
    if isinstance(raw, dict):
        chunks.extend(str(x) for x in raw.get("warnings") or [])
    return " ".join(chunks).lower()


def _agent(meta_by_id: Dict[str, Dict[str, Any]], aid: str) -> Dict[str, Any]:
    return meta_by_id.get(aid, {"agent_id": aid, "score": 0.5, "confidence": 0.0, "uncertainty": 1.0, "usable": False})


def _image_ai_style_strength(agent_1: Dict[str, Any]) -> float:
    """Estimate synthetic portrait/image style evidence from Agent 1 fields."""
    ev_values = [
        _num_from_evidence(agent_1, "synthetic_style_score"),
        _num_from_evidence(agent_1, "chromatic_halo_score"),
        _num_from_evidence(agent_1, "channel_edge_score"),
        _num_from_evidence(agent_1, "clean_background_score") * 0.85,
        _num_from_evidence(agent_1, "portrait_composition_score") * 0.55,
        _num_from_evidence(agent_1, "model_detector_score"),
        _num_from_evidence(agent_1, "learned_forgery_score"),
    ]
    return clamp(max(ev_values or [0.0]))


def _agent2_is_weak_authentic_veto(agent_2: Dict[str, Any]) -> bool:
    """Agent 2 should not strongly cancel AI evidence when its own evidence is low reliability."""
    if not agent_2.get("usable"):
        return False
    score = float(agent_2.get("score", 0.5))
    if score >= 0.42:
        return False
    text = _evidence_text(agent_2)
    uncertainty = float(agent_2.get("uncertainty", 1.0))
    warning_count = int(agent_2.get("warning_count", 0))
    return warning_count > 0 or uncertainty >= 0.55 or "low" in text or "blur" in text or "compression" in text


def _normalized_above(value: float, start: float, full: float) -> float:
    if full <= start:
        return 0.0
    return clamp((float(value) - start) / (full - start))


def _apply_ai_generation_calibration_v2(
    feature_bundle: Dict[str, Any],
    raw_score: float,
    interactions: List[Dict[str, Any]],
) -> Tuple[float, bool, List[str]]:
    """
    Calibrate known AI-generation patterns without sample-specific hardcoding.

    This layer is intentionally after attention and before verdict thresholds. It
    addresses a pattern found in testing: real samples are pushed low by multiple
    clean agents, while AI samples often contain 2+ medium/high synthetic cues but
    remain trapped in the uncertainty band because one low-reliability authentic
    cue cancels them. The rules below only fire from agent evidence, media type,
    confidence/uncertainty, and cross-modal agreement—not filenames or labels.
    """
    meta_by_id = {m["agent_id"]: m for m in feature_bundle["token_meta"]}
    profile = feature_bundle.get("media_profile", "image")
    a1 = _agent(meta_by_id, "agent_1")
    a2 = _agent(meta_by_id, "agent_2")
    a3 = _agent(meta_by_id, "agent_3")
    a4 = _agent(meta_by_id, "agent_4")
    notes: List[str] = []
    ai_signal_active = False
    adjusted = float(raw_score)

    s1, s2, s3, s4 = (float(a.get("score", 0.5)) for a in (a1, a2, a3, a4))
    c1, c3, c4 = (float(a.get("confidence", 0.0)) for a in (a1, a3, a4))
    style = _image_ai_style_strength(a1)
    weak_a2_veto = _agent2_is_weak_authentic_veto(a2)
    strong_clean_opposition = sum(
        1
        for m in meta_by_id.values()
        if m.get("usable")
        and float(m.get("score", 0.5)) <= 0.35
        and float(m.get("confidence", 0.0)) >= 0.75
        and float(m.get("uncertainty", 1.0)) <= 0.35
    )

    if profile == "image" and strong_clean_opposition < 2 and a1.get("usable") and a3.get("usable"):
        facial_high = s1 >= 0.65 or (s1 >= 0.58 and style >= 0.58)
        single_frame_high = s3 >= 0.60
        strong_image_ai = facial_high and single_frame_high
        very_stylized = s1 >= 0.68 and style >= 0.62
        if strong_image_ai or very_stylized:
            f_strength = _normalized_above(s1, 0.55, 0.82)
            t_strength = _normalized_above(s3, 0.55, 0.85)
            style_strength = _normalized_above(style, 0.45, 0.85)
            strength = clamp(0.35 * f_strength + 0.35 * t_strength + 0.30 * style_strength)
            target = 0.60 + 0.065 * strength
            if weak_a2_veto:
                target += 0.025
                notes.append("low-reliability Agent 2 authentic cue limited; image AI coalition preserved")
            adjusted = max(adjusted, clamp(target))
            ai_signal_active = True
            interactions.append({
                "type": "image_ai_generation_coalition",
                "agents": ["agent_1", "agent_3"],
                "effect": "facial synthetic-style evidence plus single-frame face/background inconsistency increased AI-generated image score",
                "strength": round(strength, 4),
            })

    if profile == "video_audio" and strong_clean_opposition < 2 and a3.get("usable"):
        temporal_core = s3 >= 0.60 and c3 >= 0.55
        facial_core = a1.get("usable") and (s1 >= 0.55 or (s1 >= 0.42 and _num_from_evidence(a1, "model_detector_score", "learned_forgery_score") >= 0.52))
        avsync_core = a4.get("usable") and (s4 >= 0.55 or (s4 >= 0.52 and abs(_num_from_evidence(a4, "sync_error_seconds", "estimated_offset_seconds")) >= 0.55))
        lighting_neutral_or_suspicious = a2.get("usable") and s2 >= 0.46
        coalition_count = int(bool(facial_core)) + int(bool(avsync_core)) + int(bool(lighting_neutral_or_suspicious))
        if temporal_core and coalition_count >= 1:
            t_strength = _normalized_above(s3, 0.58, 0.78)
            f_strength = _normalized_above(s1, 0.42, 0.68) if facial_core else 0.0
            a_strength = _normalized_above(s4, 0.52, 0.68) if avsync_core else 0.0
            l_strength = _normalized_above(s2, 0.46, 0.62) if lighting_neutral_or_suspicious else 0.0
            strength = clamp(0.45 * t_strength + 0.22 * f_strength + 0.22 * a_strength + 0.11 * l_strength)
            target = 0.585 + 0.06 * strength
            if coalition_count >= 2:
                target += 0.03
            if weak_a2_veto:
                target += 0.02
                notes.append("low-reliability Agent 2 authentic cue limited; video AI coalition preserved")
            adjusted = max(adjusted, clamp(target))
            ai_signal_active = True
            agents = ["agent_3"]
            if facial_core:
                agents.append("agent_1")
            if avsync_core:
                agents.append("agent_4")
            if lighting_neutral_or_suspicious:
                agents.append("agent_2")
            interactions.append({
                "type": "video_ai_generation_coalition",
                "agents": agents,
                "effect": "temporal instability combined with supporting facial/audio/visual cues increased AI-generated video score",
                "strength": round(strength, 4),
            })

    if adjusted > raw_score + 1e-6:
        notes.append(f"fusion_calibration_v2 raised raw_score from {round(raw_score, 4)} to {round(adjusted, 4)} based on cross-agent AI evidence")
    return clamp(adjusted), ai_signal_active, notes


def _heuristic_attention_fusion(feature_bundle: Dict[str, Any], media_type: str, has_audio: bool, demo_mode: bool) -> Dict[str, Any]:
    meta = feature_bundle["token_meta"]
    media_profile = feature_bundle["media_profile"]
    usable = [m for m in meta if m.get("usable") and _media_prior(m["agent_id"], media_profile) > 0.0]

    if not usable:
        return _empty_cross_attention_result(feature_bundle, "No usable forensic agents were available for fusion.")

    interaction_bonus, interactions, primary_signals, high_risk_agents = _interaction_analysis(feature_bundle)

    logits: List[float] = []
    usable_for_logits: List[Dict[str, Any]] = []
    reliability_by_agent: Dict[str, float] = {}
    evidence_strength_by_agent: Dict[str, float] = {}

    for m in usable:
        aid = m["agent_id"]
        reliability = _calc_reliability(m, demo_mode)
        prior = _media_prior(aid, media_profile)
        evidence_strength = abs(float(m.get("score", 0.5)) - 0.5) * float(m.get("confidence", 0.0))
        reliability_by_agent[aid] = reliability
        evidence_strength_by_agent[aid] = clamp(evidence_strength * 2.0)
        if reliability <= 0.0 or prior <= 0.0:
            continue
        # Deterministic cross-attention logit. Reliability and media prior act as
        # key quality; evidence strength and interaction bonuses act as query-token
        # compatibility terms.
        logit = math.log(reliability + EPS) + math.log(prior + EPS) + (1.25 * evidence_strength) + interaction_bonus.get(aid, 0.0)
        logits.append(logit)
        usable_for_logits.append(m)

    if not usable_for_logits:
        return _empty_cross_attention_result(feature_bundle, "All usable agents were masked by reliability/media-prior gates.")

    weights = _softmax(logits)
    raw_score = sum(float(m.get("score", 0.5)) * w for m, w in zip(usable_for_logits, weights))

    # Interaction rules influence confidence through attention and can gently pull
    # the score only when cross-modal evidence agrees. This avoids a hardcoded
    # verdict while rewarding reliable agreement.
    suspicious_pair_strength = sum(i.get("strength", 0.0) for i in interactions if "agreement" in str(i.get("type", "")))
    if suspicious_pair_strength > 0:
        raw_score = clamp(raw_score + min(0.06, 0.025 * suspicious_pair_strength))

    raw_score, ai_coalition_active, ai_calibration_notes = _apply_ai_generation_calibration_v2(
        feature_bundle, raw_score, interactions
    )

    scores = [float(m.get("score", 0.5)) for m in usable_for_logits]
    disagreement = pstdev(scores) if len(scores) > 1 else 0.0
    agreement = agreement_from_disagreement(disagreement)
    avg_uncertainty = sum(float(m.get("uncertainty", 1.0)) for m in usable_for_logits) / len(usable_for_logits)
    fallback_ratio = sum(1 for m in usable_for_logits if m.get("model_backend") == "fallback") / len(usable_for_logits)
    failed_agent_ratio = sum(1 for m in meta if m.get("error_present") or m.get("status") == "failed") / len(meta)

    # Do not penalize Agent 4 when audio is not expected; penalize failed/expected
    # modalities that should have contributed.
    expected_missing = [m for m in meta if m.get("expected_by_media") and not m.get("usable")]
    missing_modality_ratio = len(expected_missing) / len(meta)

    uncertainty = (
        0.20
        + 0.35 * disagreement
        + 0.15 * missing_modality_ratio
        + 0.15 * failed_agent_ratio
        + 0.10 * fallback_ratio
        + 0.15 * avg_uncertainty
    )

    usable_count = len(usable_for_logits)
    suspicious_count = sum(1 for m in usable_for_logits if _is_suspicious(m))
    clean_count = sum(1 for m in usable_for_logits if _is_clean(m))
    strong_disagreement = suspicious_count >= 1 and clean_count >= 1

    if usable_count >= 3 and (suspicious_count >= 3 or clean_count >= 3) and disagreement < 0.18:
        uncertainty -= 0.10
    if suspicious_pair_strength > 0.4:
        uncertainty -= 0.06
    if abs(raw_score - 0.5) > 0.23 and usable_count >= 2 and not strong_disagreement:
        uncertainty -= 0.06
    if strong_disagreement:
        if ai_coalition_active:
            uncertainty += 0.06
            agreement = "medium" if agreement == "low" else agreement
            effect = "conflicting forensic evidence kept uncertainty elevated, but a multi-agent AI coalition prevented a weak authentic veto"
        else:
            uncertainty += 0.18
            agreement = "low"
            effect = "conflicting forensic evidence increased uncertainty and favored an inconclusive verdict"
        interactions.append({
            "type": "strong_disagreement",
            "agents": [m["agent_id"] for m in usable_for_logits if _is_suspicious(m) or _is_clean(m)],
            "effect": effect,
            "strength": round(disagreement, 4),
        })

    # Single-agent evidence cannot be high-confidence. Semantic-alone and noisy
    # lighting-alone cases should remain inconclusive unless other modalities agree.
    semantic_only_suspicious = usable_count == 1 and usable_for_logits[0]["agent_id"] == "agent_5" and _is_suspicious(usable_for_logits[0])
    if usable_count == 1:
        uncertainty += 0.22
        raw_score = clamp(0.5 + (raw_score - 0.5) * 0.70)
    if semantic_only_suspicious:
        uncertainty += 0.15
        raw_score = min(raw_score, 0.58)

    calibrated = calibrate_score(raw_score)
    if strong_disagreement and not ai_coalition_active and AUTHENTIC_THRESHOLD <= calibrated <= 0.70:
        calibrated = clamp(0.5 + (calibrated - 0.5) * 0.45)

    verdict = verdict_from_fusion_score(calibrated)
    if semantic_only_suspicious:
        verdict = "UNCERTAIN"
    if usable_count == 1 and verdict != "UNCERTAIN" and abs(raw_score - 0.5) < 0.38:
        verdict = "UNCERTAIN"

    uncertainty = clamp(uncertainty)
    if verdict == "UNCERTAIN":
        uncertainty = max(uncertainty, 0.45 if usable_count > 1 else 0.58)
    if usable_count == 1:
        uncertainty = max(uncertainty, 0.55)
    confidence = clamp(1.0 - uncertainty)
    if usable_count == 1:
        confidence = min(confidence, 0.45)
        uncertainty = max(uncertainty, 1.0 - confidence)

    attention_weights = {m["agent_name"]: round(w, 4) for m, w in zip(usable_for_logits, weights)}
    # Include masked agents explicitly for frontend/debug transparency.
    for m in meta:
        attention_weights.setdefault(m["agent_name"], 0.0)
    attention_weights = dict(sorted(attention_weights.items(), key=lambda kv: kv[0]))

    if verdict == "MANIPULATED":
        recommendation = "Strong cross-modal forensic indicators of manipulation. Escalate for expert review before publication or legal use."
    elif verdict == "AUTHENTIC":
        recommendation = "No strong manipulation indicators detected across usable forensic agents. Routine verification is still advised for high-stakes use."
    else:
        recommendation = "Evidence is weak, missing, or conflicting. Treat the result as inconclusive and verify independently."

    return {
        "verdict": verdict,
        "fusion_score": round4(calibrated),
        "raw_score": round4(raw_score),
        "confidence": round4(confidence),
        "uncertainty": round4(uncertainty),
        "weights_used": attention_weights.copy(),
        "attention_weights": attention_weights,
        "fusion_backend": "cross_attention_heuristic",
        "high_risk_agents": high_risk_agents,
        "usable_agent_count": usable_count,
        "agent_agreement": agreement,
        "primary_signals": primary_signals[:8],
        "cross_modal_interactions": interactions,
        "missing_modalities": feature_bundle.get("missing_modalities", []),
        "recommendation": recommendation,
        "debug": {
            "feature_dim": feature_bundle["feature_dim"],
            "usable_agents": feature_bundle["usable_agents"],
            "masked_agents": feature_bundle["masked_agents"],
            "calibration_notes": [
                f"verdict thresholds: >{MANIPULATED_THRESHOLD}=MANIPULATED, <{AUTHENTIC_THRESHOLD}=AUTHENTIC, otherwise UNCERTAIN",
                "deterministic attention used because no trained cross_attention_fusion.pt was loaded",
                "fusion_calibration_v2 enabled: multi-agent AI-generation coalitions and weak-authentic-veto limiting",
                f"media_profile={media_profile}",
                *ai_calibration_notes,
            ],
            "reliability": {AGENT_REGISTRY[aid]["agent_name"]: round(v, 4) for aid, v in reliability_by_agent.items()},
            "evidence_strength": {AGENT_REGISTRY[aid]["agent_name"]: round(v, 4) for aid, v in evidence_strength_by_agent.items()},
        },
    }


def _empty_cross_attention_result(feature_bundle: Dict[str, Any], note: str) -> Dict[str, Any]:
    return {
        "verdict": "UNCERTAIN",
        "fusion_score": 0.5,
        "raw_score": 0.5,
        "confidence": 0.1,
        "uncertainty": 0.9,
        "weights_used": {m["agent_name"]: 0.0 for m in feature_bundle.get("token_meta", [])},
        "attention_weights": {m["agent_name"]: 0.0 for m in feature_bundle.get("token_meta", [])},
        "fusion_backend": "cross_attention_heuristic",
        "high_risk_agents": [],
        "usable_agent_count": 0,
        "agent_agreement": "low",
        "primary_signals": [],
        "cross_modal_interactions": [],
        "missing_modalities": feature_bundle.get("missing_modalities", []),
        "recommendation": "Insufficient usable forensic evidence. Independent human verification required.",
        "debug": {
            "feature_dim": feature_bundle.get("feature_dim", 0),
            "usable_agents": feature_bundle.get("usable_agents", []),
            "masked_agents": feature_bundle.get("masked_agents", []),
            "calibration_notes": [note],
        },
    }


def _load_trained_model(feature_dim: int):
    if torch is None or CrossAttentionFusionNet is None or not MODEL_PATH.exists():
        return None, None
    try:
        checkpoint = torch.load(str(MODEL_PATH), map_location="cpu")
        config = {}
        state = checkpoint
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
            config = checkpoint.get("config") or {}
        model = CrossAttentionFusionNet(
            feature_dim=int(config.get("feature_dim", feature_dim)),
            num_agents=int(config.get("num_agents", 5)),
            hidden_dim=int(config.get("hidden_dim", 64)),
            num_heads=int(config.get("num_heads", 4)),
            num_layers=int(config.get("num_layers", 2)),
            dropout=float(config.get("dropout", 0.1)),
        )
        model.load_state_dict(state)
        model.eval()
        return model, config
    except Exception as exc:
        return None, {"load_error": f"{type(exc).__name__}: {exc}"}


def _trained_cross_attention_fusion(feature_bundle: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if torch is None:
        return None
    if not any(feature_bundle.get("usable_mask", [])):
        return None
    model, load_info = _load_trained_model(feature_bundle["feature_dim"])
    if model is None:
        return None
    try:
        features = torch.tensor([feature_bundle["tokens"]], dtype=torch.float32)
        usable_mask = torch.tensor([feature_bundle["usable_mask"]], dtype=torch.bool)
        with torch.no_grad():
            out = model(features, usable_mask)
        score = clamp(float(out["score"][0].item()))
        confidence = clamp(float(out["confidence"][0].item()))
        uncertainty = clamp(float(out["uncertainty"][0].item()))
        attn = out["attention"][0].detach().cpu().tolist()
        token_meta = feature_bundle["token_meta"]
        attention_weights = {
            m["agent_name"]: round(float(attn[i]) if i < len(attn) and m.get("usable") else 0.0, 4)
            for i, m in enumerate(token_meta)
        }
        total = sum(attention_weights.values())
        if total > 0:
            attention_weights = {k: round(v / total, 4) for k, v in attention_weights.items()}
        verdict = verdict_from_fusion_score(score)
        return {
            "verdict": verdict,
            "fusion_score": round4(score),
            "raw_score": round4(score),
            "confidence": round4(confidence),
            "uncertainty": round4(uncertainty),
            "weights_used": attention_weights.copy(),
            "attention_weights": attention_weights,
            "fusion_backend": "cross_attention_trained",
            "high_risk_agents": [m["agent_name"] for m in token_meta if m.get("usable") and m.get("score", 0.5) >= 0.70],
            "usable_agent_count": sum(1 for m in token_meta if m.get("usable")),
            "agent_agreement": "medium",
            "primary_signals": [],
            "cross_modal_interactions": [],
            "missing_modalities": feature_bundle.get("missing_modalities", []),
            "recommendation": "Trained Cross-Attention fusion completed. Review attention weights and agent evidence before high-stakes use.",
            "debug": {
                "feature_dim": feature_bundle["feature_dim"],
                "usable_agents": feature_bundle["usable_agents"],
                "masked_agents": feature_bundle["masked_agents"],
                "calibration_notes": ["trained cross_attention_fusion.pt loaded", f"model_path={MODEL_PATH}"],
                "model_config": load_info or {},
            },
        }
    except Exception:
        return None


def cross_attention_fuse_agent_results(
    agent_results: List[Dict[str, Any]],
    media_type: str,
    has_audio: bool,
    demo_mode: bool = False,
) -> Dict[str, Any]:
    """Public Cross-Attention fusion entrypoint. Raises only for unexpected bugs."""
    feature_bundle = build_fusion_features(agent_results, media_type, has_audio, demo_mode=demo_mode)

    trained = _trained_cross_attention_fusion(feature_bundle)
    if trained is not None:
        return trained

    return _heuristic_attention_fusion(feature_bundle, media_type, has_audio, demo_mode)
