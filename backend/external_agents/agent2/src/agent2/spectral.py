from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .utils import clamp01, normalize_map, robust_norm, to_gray_float_bgr


def _radial_profile(magnitude: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)
    max_r = min(cx, cy)
    radial_mean = np.bincount(r.ravel(), magnitude.ravel()) / (np.bincount(r.ravel()) + 1e-6)
    radii = np.arange(len(radial_mean))[:max_r]
    return radii[1:], radial_mean[1:max_r]


def analyze_fft(image_bgr: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    gray = to_gray_float_bgr(image_bgr)
    # Hann window reduces edge leakage.
    h, w = gray.shape
    win_y = np.hanning(h).reshape(-1, 1)
    win_x = np.hanning(w).reshape(1, -1)
    windowed = gray * (win_y @ win_x)

    f = np.fft.fft2(windowed)
    fshift = np.fft.fftshift(f)
    power = np.abs(fshift) ** 2
    log_power = np.log1p(power)

    radii, profile = _radial_profile(log_power)
    if len(radii) < 10:
        return {"fft_anomaly_score": 0.0, "fft_slope_deviation": 0.0, "high_freq_ratio": 0.0, "periodic_peak_score": 0.0}, normalize_map(log_power)

    # Natural images have a roughly power-law decay. Large slope deviations are suspicious.
    x = np.log(radii + 1e-6)
    y = np.log(profile + 1e-6)
    slope = float(np.polyfit(x, y, 1)[0])
    slope_deviation = abs(slope + 1.0)  # log(log-power) empirical target around -1 for natural photographs.
    slope_score = robust_norm(slope_deviation, 0.18, 0.90)

    h2, w2 = log_power.shape
    cy, cx = h2 // 2, w2 // 2
    yy, xx = np.ogrid[:h2, :w2]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    rmax = min(cx, cy)
    high_mask = (dist > 0.65 * rmax) & (dist < 0.95 * rmax)
    mid_mask = (dist > 0.25 * rmax) & (dist <= 0.65 * rmax)
    high_energy = float(np.mean(log_power[high_mask]))
    mid_energy = float(np.mean(log_power[mid_mask]) + 1e-6)
    high_freq_ratio = high_energy / mid_energy
    high_score = robust_norm(high_freq_ratio, 0.88, 1.35)

    # Periodic peak score: sharp isolated spectral peaks excluding center.
    masked = log_power.copy()
    masked[cy - 8:cy + 9, cx - 8:cx + 9] = np.median(masked)
    peak = float(np.percentile(masked, 99.85))
    med = float(np.median(masked) + 1e-6)
    periodic_peak_score = robust_norm(peak / med, 2.2, 6.0)

    fft_score = clamp01(0.40 * slope_score + 0.35 * high_score + 0.25 * periodic_peak_score)
    spectrum_vis = normalize_map(log_power)
    return {
        "fft_anomaly_score": fft_score,
        "fft_slope_deviation": clamp01(slope_score),
        "high_freq_ratio": clamp01(high_score),
        "periodic_peak_score": clamp01(periodic_peak_score),
        "fft_slope": slope,
    }, spectrum_vis


def analyze_dct(image_bgr: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    gray = to_gray_float_bgr(image_bgr)
    h, w = gray.shape
    h8, w8 = h - h % 8, w - w % 8
    if h8 < 16 or w8 < 16:
        return {"dct_artifact_score": 0.0, "dct_high_frequency_energy": 0.0, "block_boundary_score": 0.0}, np.zeros_like(gray)
    crop = gray[:h8, :w8]
    blocks = crop.reshape(h8 // 8, 8, w8 // 8, 8).swapaxes(1, 2)

    hf_energies = []
    dct_map = np.zeros((h8, w8), dtype=np.float32)
    high_mask = np.zeros((8, 8), dtype=bool)
    for u in range(8):
        for v in range(8):
            if u + v >= 6:
                high_mask[u, v] = True

    for by in range(blocks.shape[0]):
        for bx in range(blocks.shape[1]):
            block = blocks[by, bx].astype(np.float32) - 0.5
            d = cv2.dct(block)
            low_energy = float(np.mean(np.abs(d[0:3, 0:3])) + 1e-6)
            hf_energy = float(np.mean(np.abs(d[high_mask]))) / low_energy
            hf_energies.append(hf_energy)
            dct_map[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = hf_energy

    hf_mean = float(np.mean(hf_energies))
    hf_var = float(np.var(hf_energies))
    hf_score = robust_norm(hf_mean, 0.08, 0.38)
    hf_var_score = robust_norm(hf_var, 0.002, 0.045)

    # 8x8 boundary discontinuity.
    vertical = np.abs(np.diff(crop, axis=1))
    horizontal = np.abs(np.diff(crop, axis=0))
    v_cols = np.arange(7, w8 - 1, 8)
    h_rows = np.arange(7, h8 - 1, 8)
    block_boundary = 0.0
    if len(v_cols) and len(h_rows):
        boundary = float((np.mean(vertical[:, v_cols]) + np.mean(horizontal[h_rows, :])) / 2)
        non = float((np.mean(vertical) + np.mean(horizontal)) / 2 + 1e-6)
        block_boundary = robust_norm(boundary / non, 1.05, 1.7)

    score = clamp01(0.45 * hf_score + 0.25 * hf_var_score + 0.30 * block_boundary)
    full_map = cv2.resize(normalize_map(dct_map), (w, h), interpolation=cv2.INTER_CUBIC)
    return {
        "dct_artifact_score": score,
        "dct_high_frequency_energy": clamp01(hf_score),
        "dct_energy_variance": clamp01(hf_var_score),
        "block_boundary_score": clamp01(block_boundary),
    }, full_map
