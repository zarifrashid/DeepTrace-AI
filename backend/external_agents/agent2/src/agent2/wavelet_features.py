from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .utils import clamp01, normalize_map, robust_norm, to_gray_float_bgr

try:
    import pywt  # type: ignore
except Exception:  # pragma: no cover
    pywt = None


def _fallback_pyramid_wavelet(gray: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    current = gray.copy()
    detail_scores = []
    maps = []
    for _ in range(3):
        blur = cv2.GaussianBlur(current, (5, 5), 0)
        detail = np.abs(current - blur)
        detail_scores.append(float(np.var(detail)))
        maps.append(cv2.resize(detail, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC))
        current = cv2.pyrDown(current)
        if min(current.shape) < 32:
            break
    detail_energy = float(np.mean(detail_scores)) if detail_scores else 0.0
    score = robust_norm(detail_energy, 0.0003, 0.004)
    heat = normalize_map(np.mean(maps, axis=0)) if maps else np.zeros_like(gray)
    return {
        "wavelet_irregularity": score,
        "wavelet_detail_energy": clamp01(score),
        "wavelet_directional_imbalance": 0.0,
        "wavelet_method": 0.0,
    }, heat


def analyze_wavelets(image_bgr: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    gray = to_gray_float_bgr(image_bgr)
    if pywt is None:
        return _fallback_pyramid_wavelet(gray)

    current = gray.copy()
    detail_energies = []
    directional_imbalances = []
    maps = []
    levels = 0
    for _ in range(3):
        if min(current.shape) < 32:
            break
        cA, (cH, cV, cD) = pywt.dwt2(current, "haar")
        eH, eV, eD = float(np.var(cH)), float(np.var(cV)), float(np.var(cD))
        detail_energy = (eH + eV + eD) / 3.0
        imbalance = max(eH, eV, eD) / (min(eH, eV, eD) + 1e-8)
        detail_energies.append(detail_energy)
        directional_imbalances.append(imbalance)
        detail_map = np.abs(cH) + np.abs(cV) + np.abs(cD)
        maps.append(cv2.resize(detail_map, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC))
        current = cA
        levels += 1

    if not detail_energies:
        return _fallback_pyramid_wavelet(gray)

    # Multi-scale anomalous detail energy and directional imbalance.
    energy_mean = float(np.mean(detail_energies))
    energy_var = float(np.var(detail_energies))
    imbalance_mean = float(np.mean(directional_imbalances))
    energy_score = robust_norm(energy_mean, 0.00035, 0.006)
    var_score = robust_norm(energy_var, 0.000001, 0.00004)
    imbalance_score = robust_norm(imbalance_mean, 1.4, 5.0)
    score = clamp01(0.50 * energy_score + 0.25 * var_score + 0.25 * imbalance_score)
    heat = normalize_map(np.mean(maps, axis=0))
    return {
        "wavelet_irregularity": score,
        "wavelet_detail_energy": clamp01(energy_score),
        "wavelet_scale_variance": clamp01(var_score),
        "wavelet_directional_imbalance": clamp01(imbalance_score),
        "wavelet_levels": float(levels),
    }, heat
