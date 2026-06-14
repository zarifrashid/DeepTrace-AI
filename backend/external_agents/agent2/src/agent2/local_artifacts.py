from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.stats import kurtosis, skew

from .utils import clamp01, normalize_map, robust_norm, to_gray_float_bgr


def _neighbor_prediction_residual(gray: np.ndarray) -> np.ndarray:
    """NPR-inspired residual: actual pixel minus local neighbor prediction.

    This is not the official NPR model. It is a lightweight, no-weight, local artifact
    detector inspired by the idea that generated images often disturb neighboring
    pixel relationships.
    """
    kernel = np.array([
        [1, 2, 1],
        [2, 0, 2],
        [1, 2, 1],
    ], dtype=np.float32)
    kernel /= kernel.sum()
    pred = cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT)
    return gray - pred


def _periodicity_score(residual: np.ndarray) -> float:
    # Detect grid-like periodic residual structures via FFT of residual energy.
    energy = np.abs(residual)
    spectrum = np.fft.fftshift(np.fft.fft2(energy))
    mag = np.log1p(np.abs(spectrum))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    mag[max(0, cy - 5):min(h, cy + 6), max(0, cx - 5):min(w, cx + 6)] = 0
    # Ratio between top peaks and median background.
    top = float(np.percentile(mag, 99.7))
    med = float(np.median(mag) + 1e-6)
    return robust_norm(top / med, 4.0, 14.0)


def analyze_local_artifacts(image_bgr: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    gray = to_gray_float_bgr(image_bgr)
    # Work at a stable size for consistent thresholds.
    small = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA) if max(gray.shape) > 512 else gray
    residual = _neighbor_prediction_residual(small)
    abs_res = np.abs(residual)

    residual_energy = float(np.mean(abs_res))
    residual_std = float(np.std(residual))
    residual_kurtosis = float(kurtosis(residual.flatten(), fisher=False, bias=False))
    residual_skew = abs(float(skew(residual.flatten(), bias=False)))
    periodicity = _periodicity_score(residual)

    # Generated/composited images often show elevated residual energy or unnatural residual shape.
    energy_score = robust_norm(residual_energy, 0.006, 0.030)
    std_score = robust_norm(residual_std, 0.010, 0.055)
    kurt_score = robust_norm(abs(residual_kurtosis - 3.0), 1.0, 8.0)
    skew_score = robust_norm(residual_skew, 0.20, 2.50)

    score = clamp01(
        0.34 * energy_score +
        0.24 * std_score +
        0.22 * periodicity +
        0.12 * kurt_score +
        0.08 * skew_score
    )

    heat = normalize_map(abs_res)
    heat = cv2.resize(heat, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)

    return {
        "local_npr_score": score,
        "residual_energy": clamp01(energy_score),
        "residual_std_score": clamp01(std_score),
        "residual_periodicity": clamp01(periodicity),
        "residual_kurtosis_score": clamp01(kurt_score),
        "residual_skew_score": clamp01(skew_score),
    }, heat
