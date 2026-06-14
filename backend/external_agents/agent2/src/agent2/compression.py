from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from .utils import clamp01, robust_norm, to_gray_float_bgr


def estimate_blur_level(image_bgr: np.ndarray) -> float:
    gray = (to_gray_float_bgr(image_bgr) * 255).astype(np.uint8)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Natural sharp images often >150; blurry/compressed often <30.
    blur = 1.0 - robust_norm(lap_var, 25.0, 180.0)
    return clamp01(blur)


def estimate_blockiness(image_bgr: np.ndarray) -> float:
    gray = to_gray_float_bgr(image_bgr)
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0

    # Difference at 8x8 JPEG block boundaries versus non-boundary neighbors.
    vertical_diffs = np.abs(np.diff(gray, axis=1))
    horizontal_diffs = np.abs(np.diff(gray, axis=0))

    v_boundary_cols = np.arange(7, w - 1, 8)
    h_boundary_rows = np.arange(7, h - 1, 8)
    if len(v_boundary_cols) == 0 or len(h_boundary_rows) == 0:
        return 0.0

    v_boundary = float(np.mean(vertical_diffs[:, v_boundary_cols]))
    h_boundary = float(np.mean(horizontal_diffs[h_boundary_rows, :]))

    v_non = float(np.mean(np.delete(vertical_diffs, v_boundary_cols, axis=1))) if vertical_diffs.shape[1] > len(v_boundary_cols) else v_boundary
    h_non = float(np.mean(np.delete(horizontal_diffs, h_boundary_rows, axis=0))) if horizontal_diffs.shape[0] > len(h_boundary_rows) else h_boundary

    boundary = (v_boundary + h_boundary) / 2.0
    non_boundary = (v_non + h_non) / 2.0 + 1e-6
    ratio = boundary / non_boundary
    return robust_norm(ratio, 1.05, 1.8)


def estimate_noise_level(image_bgr: np.ndarray) -> float:
    gray = to_gray_float_bgr(image_bgr)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray - blur
    mad = float(np.median(np.abs(residual - np.median(residual))))
    return robust_norm(mad, 0.006, 0.035)


def estimate_compression(image_bgr: np.ndarray) -> Dict[str, float]:
    block = estimate_blockiness(image_bgr)
    blur = estimate_blur_level(image_bgr)
    noise = estimate_noise_level(image_bgr)
    # Compression often increases blockiness and blur; noise may also appear in low quality uploads.
    compression_level = clamp01(0.55 * block + 0.30 * blur + 0.15 * noise)
    return {
        "compression_level": compression_level,
        "blockiness": block,
        "blur_level": blur,
        "noise_level": noise,
    }
