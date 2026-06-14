from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .utils import clamp01, safe_mean, safe_std


def frame_score(metrics: Dict[str, float], mode: str = "image") -> float:
    learned = metrics.get("learned_forgery_score", 0.0)
    identity = metrics.get("identity_consistency_score", 0.0)
    boundary = metrics.get("face_boundary_score", 0.0)
    geometry = metrics.get("landmark_geometry_score", 0.0)
    synthetic = metrics.get("synthetic_style_score", 0.0)
    temporal = metrics.get("temporal_identity_drift_score", 0.0)
    quality_artifact = metrics.get("quality_artifact_score", 0.0)

    if mode == "video":
        score = (
            0.24 * learned
            + 0.24 * temporal
            + 0.14 * identity
            + 0.12 * boundary
            + 0.10 * geometry
            + 0.12 * synthetic
            + 0.04 * quality_artifact
        )
    else:
        score = (
            0.24 * learned
            + 0.14 * identity
            + 0.12 * boundary
            + 0.10 * geometry
            + 0.36 * synthetic
            + 0.04 * quality_artifact
        )

    # ------------------------------------------------------------------
    # Override rules, applied in a single documented, deterministic order.
    #
    # Precedence (highest priority last-writer-wins per category):
    #   1. Safety caps (rules A/B) establish an upper bound ("capped_by") on
    #      the score when evidence is weak/unreliable.
    #   2. Boost rules (rules C-F) may raise the score above the raw
    #      weighted sum, but a boost is only allowed to exceed an active
    #      safety cap if the boost rule's own trigger condition is strong
    #      enough to justify overriding that specific cap (see comments
    #      below). Otherwise boosts are clamped to the active cap.
    #   3. The final low-quality cap (rule G) is applied last and always
    #      wins, since unreliable face evidence should never be reported as
    #      a high score regardless of any earlier boosts.
    # ------------------------------------------------------------------
    face_quality = metrics.get("face_quality_score", 0.0)
    chromatic_halo = metrics.get("chromatic_halo_score", 0.0)
    portrait_comp = metrics.get("portrait_composition_score", 0.0)
    blur = metrics.get("blur_level", 0.0)

    capped_by: Optional[float] = None

    # Rule A (safety cap): a high geometry/boundary signal alone is not enough.
    strong_support = sum([
        learned >= 0.45,
        identity >= 0.45,
        boundary >= 0.45,
        geometry >= 0.50,
        synthetic >= 0.55,
        temporal >= 0.45,
    ])
    if learned < 0.30 and synthetic < 0.40 and strong_support < 3:
        capped_by = 0.26 if capped_by is None else min(capped_by, 0.26)

    # Rule B (safety cap): if only landmark geometry is high, keep the score low.
    # Real faces in casual photos can have imperfect pose/landmark asymmetry.
    if synthetic < 0.25 and learned < 0.25 and identity < 0.25 and boundary < 0.35:
        capped_by = 0.16 if capped_by is None else min(capped_by, 0.16)

    if capped_by is not None:
        score = min(score, capped_by)

    # Rule C (boost): local artifacts and coherence/boundary agree. This boost is
    # small and respects any active safety cap from rules A/B - it is not strong
    # enough evidence on its own to override a "weak evidence" cap.
    if learned >= 0.42 and (identity >= 0.38 or boundary >= 0.42) and face_quality >= 0.45:
        boosted = min(score + 0.06, 0.58)
        score = min(boosted, capped_by) if capped_by is not None else boosted

    # Rule D (boost): a real learned ONNX detector returning a strong fake score is
    # treated as strong, self-sufficient evidence. This boost is allowed to override
    # rules A/B's safety caps, because a strong learned-model signal is exactly the
    # kind of independent evidence those caps are meant to defer to.
    if learned >= 0.75 and face_quality >= 0.45:
        score = max(score, min(0.82, 0.60 + 0.22 * learned))
    elif learned >= 0.60 and (synthetic >= 0.35 or boundary >= 0.25 or identity >= 0.25) and face_quality >= 0.45:
        score = max(score, 0.56 + 0.14 * learned)

    # Rule E (boost): strong synthetic-portrait branch. Kept from V2.2/V2.3 to
    # improve detection of AI-style face portraits beyond landmark ratios alone.
    # Like rule D, this boost is allowed to override rules A/B's safety caps,
    # since a strong synthetic-style signal is itself independent evidence.
    if synthetic >= 0.62 and face_quality >= 0.45:
        score = max(score, min(0.72, 0.58 + 0.18 * synthetic))
    elif synthetic >= 0.50 and (learned >= 0.12 or boundary >= 0.20) and face_quality >= 0.45:
        score = max(score, 0.55 + 0.12 * synthetic)

    # Rule F (boost): V2.3/V2.4 targeted improvement for blurry AI/stylized portraits.
    # The combined synthetic_style_score can stay below rule E's 0.50/0.62 trigger
    # even when two highly specific cues agree: strong chromatic halo + very
    # centered portrait composition. Do not let blur suppress this pattern
    # completely; keep the face_quality guard to avoid tiny or unusable faces.
    # Also allowed to override rules A/B's safety caps for the same reason as D/E.
    if chromatic_halo >= 0.60 and portrait_comp >= 0.75 and face_quality >= 0.50:
        ai_portrait_score = 0.62 + 0.16 * chromatic_halo + 0.10 * portrait_comp - 0.05 * blur
        score = max(score, min(0.78, ai_portrait_score))

    # Rule G (final safety cap, applied last and always wins): if the face quality
    # is very low, the evidence is unreliable regardless of any boosts above.
    if metrics.get("face_quality_score", 1.0) < 0.30:
        score = min(score, 0.42)

    return clamp01(score)


def aggregate_frame_scores(frame_scores: List[float]) -> float:
    if not frame_scores:
        return 0.0
    arr = np.asarray(frame_scores, dtype=np.float32)
    if len(arr) == 1:
        return clamp01(float(arr[0]))
    return clamp01(0.60 * float(np.mean(arr)) + 0.40 * float(np.percentile(arr, 85)))


def confidence_from_score(score: float, uncertainty: float, reliability_factor: float) -> float:
    # Confidence here means confidence in Agent 1's own evidence, not final media authenticity.
    distance = abs(score - 0.50) * 2.0
    return clamp01(0.45 + 0.35 * distance + 0.20 * reliability_factor - 0.25 * uncertainty)


def uncertainty_from_metrics(subscores: List[float], face_quality: float, frame_count: int, fallback_landmarks: bool) -> float:
    if not subscores:
        return 0.65
    disagreement = safe_std(subscores, default=0.0) / 0.5
    sample_penalty = 0.10 if frame_count <= 1 else 0.0
    quality_penalty = 0.28 * (1.0 - clamp01(face_quality))
    fallback_penalty = 0.08 if fallback_landmarks else 0.0
    return clamp01(0.18 + 0.42 * disagreement + sample_penalty + quality_penalty + fallback_penalty)


def reliability_label(uncertainty: float, face_quality: float, fallback_landmarks: bool) -> str:
    if uncertainty >= 0.60 or face_quality < 0.30:
        return "low"
    if uncertainty >= 0.36 or face_quality < 0.55 or fallback_landmarks:
        return "medium"
    return "high"


def verdict_from_score(score: float, uncertainty: float, applicable: bool = True) -> str:
    if not applicable:
        return "NOT_APPLICABLE"
    # Very high uncertainty should still block overclaiming, but V2.4 allows strong
    # synthetic-style evidence to become suspicious when score is high.
    if uncertainty > 0.72:
        return "UNCERTAIN"
    if score >= 0.64:
        return "SUSPICIOUS"
    if score <= 0.30:
        return "LOW_SUSPICION"
    return "UNCERTAIN"
