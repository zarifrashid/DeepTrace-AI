"""
DeepTrace Cross-Attention fusion calibration helpers.

Small, dependency-free utilities shared by the neural and deterministic fusion
paths. These functions intentionally avoid importing torch or any heavy package
so the backend can boot on lightweight deployment hosts.
"""
from __future__ import annotations

import math
from typing import Tuple

MANIPULATED_THRESHOLD = 0.58
AUTHENTIC_THRESHOLD = 0.42


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp a numeric value into a closed interval."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = lo
    return max(lo, min(hi, x))


def sigmoid(value: float) -> float:
    """Numerically safe sigmoid."""
    x = max(-60.0, min(60.0, float(value)))
    return 1.0 / (1.0 + math.exp(-x))


def calibrate_score(raw_score: float) -> float:
    """
    Calibrate the attention-weighted raw score into the final fusion scale.

    The slope keeps the system conservative near 0.5 while still allowing strong
    multi-agent evidence to cross the 0.58 / 0.42 decision thresholds.
    """
    return clamp(sigmoid(3.0 * (clamp(raw_score) - 0.5)))


def verdict_from_fusion_score(fusion_score: float) -> str:
    """Apply the project-standard final verdict thresholds exactly."""
    s = clamp(fusion_score)
    if s > MANIPULATED_THRESHOLD:
        return "MANIPULATED"
    if s < AUTHENTIC_THRESHOLD:
        return "AUTHENTIC"
    return "UNCERTAIN"


def agreement_from_disagreement(disagreement: float) -> str:
    d = clamp(disagreement, 0.0, 1.0)
    if d < 0.12:
        return "high"
    if d < 0.25:
        return "medium"
    return "low"


def round4(value: float) -> float:
    return round(clamp(value), 4)
