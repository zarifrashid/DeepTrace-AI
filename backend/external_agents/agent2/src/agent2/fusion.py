from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .utils import clamp01


def choose_weights(compression_level: float, blur_level: float) -> Dict[str, float]:
    """
    Choose adaptive weights for Agent 2 sub-signals.

    Agent 2 should not over-trust one signal.
    - NPR/local residual artifacts are the strongest signal.
    - Wavelet is useful but can be high in real photos because of camera sharpening,
      phone processing, skin texture, or background texture.
    - FFT/wavelet are reduced under compression because social-media compression
      can create frequency artifacts.
    """

    if compression_level >= 0.65 or blur_level >= 0.75:
        weights = {
            "local_npr": 0.55,
            "wavelet": 0.07,
            "dct": 0.18,
            "fft": 0.05,
            "illumination": 0.15,
        }

    elif compression_level >= 0.40:
        weights = {
            "local_npr": 0.52,
            "wavelet": 0.10,
            "dct": 0.17,
            "fft": 0.07,
            "illumination": 0.14,
        }

    else:
        weights = {
            "local_npr": 0.55,
            "wavelet": 0.08,
            "dct": 0.17,
            "fft": 0.10,
            "illumination": 0.10,
        }

    total = sum(weights.values())
    return {k: float(v / total) for k, v in weights.items()}


def fuse_frame_scores(metrics: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    weights = choose_weights(
        metrics.get("compression_level", 0.0),
        metrics.get("blur_level", 0.0),
    )

    local_npr = metrics.get("local_npr_score", 0.0)
    wavelet = metrics.get("wavelet_irregularity", 0.0)
    dct = metrics.get("dct_artifact_score", 0.0)
    fft = metrics.get("fft_anomaly_score", 0.0)
    illumination = metrics.get("illumination_inconsistency", 0.0)
    compression = metrics.get("compression_level", 0.0)
    blur = metrics.get("blur_level", 0.0)

    score = (
        weights["local_npr"] * local_npr
        + weights["wavelet"] * wavelet
        + weights["dct"] * dct
        + weights["fft"] * fft
        + weights["illumination"] * illumination
    )

    # --- Consolidated override cascade -----------------------------------
    # Three override rules can interact here. To avoid one rule silently
    # undoing another (e.g. a Safety Rule capping the score only for the
    # Positive Rule to raise it back up), all conditions are evaluated up
    # front and applied in a single documented precedence order:
    #
    #   1. Safety Rule 1 (texture-only evidence) and Safety Rule 2
    #      (illumination-only evidence) are evaluated and combined into a
    #      single safety cap (the tightest of the two that fire).
    #   2. Safety Rule 3 (weak-NPR cap) is applied on top of that, again
    #      taking the tightest cap so far.
    #   3. The Positive Rule boost is evaluated last, but only applied if
    #      neither Safety Rule 1 nor Safety Rule 3 fired for this frame.
    #      Safety Rule 1/3 fire when local_npr is weak (< 0.35 / < 0.30),
    #      which is mutually exclusive with the Positive Rule's own
    #      local_npr >= 0.38 requirement under current thresholds — this
    #      explicit check keeps that invariant true even if thresholds
    #      drift apart in the future. Safety Rule 2 does not block the
    #      Positive Rule, since it addresses a different signal
    #      (illumination) than the NPR/wavelet agreement the Positive Rule
    #      rewards.

    # Safety Rule 1:
    # Real camera photos can create very high wavelet texture irregularity.
    # If wavelet is high but NPR, DCT, and FFT are weak, treat it as texture-only evidence.
    safety_rule_1 = wavelet > 0.75 and local_npr < 0.35 and dct < 0.12 and fft < 0.35

    # Safety Rule 2:
    # Illumination alone should not push a single image too high.
    # Lighting mismatch can happen naturally from shadows, HDR, indoor lighting, etc.
    safety_rule_2 = illumination > 0.50 and local_npr < 0.35 and dct < 0.12

    # Safety Rule 3:
    # If NPR is weak, cap the score unless multiple other signals strongly agree.
    strong_support_count = sum(
        [
            local_npr >= 0.45,
            wavelet >= 0.75,
            dct >= 0.30,
            fft >= 0.45,
            illumination >= 0.55,
        ]
    )
    safety_rule_3 = local_npr < 0.30 and strong_support_count < 3

    # Positive Rule:
    # If NPR artifacts and wavelet irregularity agree on a clean image,
    # raise suspicion slightly. This helps separate AI-generated images from
    # real camera photos where wavelet may be high but NPR remains low.
    positive_rule = (
        local_npr >= 0.38
        and wavelet >= 0.75
        and compression < 0.35
        and blur < 0.30
    )

    # Step 1+2: apply whichever safety caps fire, tightest wins.
    if safety_rule_1:
        score = min(score, 0.32)
    if safety_rule_2:
        score = min(score, 0.36)
    if safety_rule_3:
        score = min(score, 0.34)

    # Step 3: Positive Rule boost only applies if no safety cap (1 or 3) was
    # triggered for this frame, so a "texture-only"/"weak-NPR" capped score
    # is never silently raised back up.
    if positive_rule and not (safety_rule_1 or safety_rule_3):
        score = min(score + 0.06, 0.50)

    return clamp01(score), weights


def aggregate_frames(frame_scores: List[float]) -> float:
    if not frame_scores:
        return 0.0

    arr = np.asarray(frame_scores, dtype=np.float32)

    # Use a mix of mean and high percentile so a short suspicious segment can matter.
    return clamp01(
        0.65 * float(np.mean(arr))
        + 0.35 * float(np.percentile(arr, 85))
    )


def uncertainty_from_subscores(
    subscores: List[float],
    compression_level: float,
    blur_level: float,
    frame_count: int,
) -> float:
    if not subscores:
        return 0.5

    disagreement = float(np.std(subscores)) / 0.5
    quality_penalty = 0.20 * compression_level + 0.15 * blur_level
    sample_penalty = 0.10 if frame_count <= 1 else 0.0

    return clamp01(
        0.18
        + 0.45 * disagreement
        + quality_penalty
        + sample_penalty
    )


def reliability_label(
    uncertainty: float,
    compression_level: float,
    blur_level: float,
) -> str:
    if uncertainty > 0.55 or compression_level > 0.80 or blur_level > 0.85:
        return "low"

    if uncertainty > 0.32 or compression_level > 0.55 or blur_level > 0.65:
        return "medium"

    return "high"


def verdict_from_score(score: float, uncertainty: float) -> str:
    # Conservative thresholds because Agent 2 is only one forensic dimension.
    if uncertainty > 0.55:
        return "UNCERTAIN"

    if score >= 0.67:
        return "SUSPICIOUS"

    if score <= 0.33:
        return "LOW_SUSPICION"

    return "UNCERTAIN"