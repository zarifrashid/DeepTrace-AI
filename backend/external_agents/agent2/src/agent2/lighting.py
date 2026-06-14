from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .utils import clamp01, normalize_map, robust_norm, to_gray_float_bgr

logger = logging.getLogger(__name__)


def _largest_face_bbox(image_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    gray_u8 = (to_gray_float_bgr(image_bgr) * 255).astype(np.uint8)
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        faces = cascade.detectMultiScale(gray_u8, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(faces) > 0:
            faces = sorted(faces, key=lambda b: int(b[2] * b[3]), reverse=True)
            x, y, w, h = faces[0]
            return int(x), int(y), int(w), int(h)
    except Exception:
        logger.debug("Face-detection cascade failed in _largest_face_bbox", exc_info=True)
    return None


def _center_proxy_bbox(image_bgr: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = image_bgr.shape[:2]
    bw, bh = int(w * 0.38), int(h * 0.48)
    x, y = (w - bw) // 2, int(h * 0.18)
    return max(0, x), max(0, y), min(bw, w), min(bh, h)


def _illumination_vector(gray: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    if np.count_nonzero(mask) < 100:
        return 0.0, 0.0
    ys, xs = np.where(mask > 0)
    vals = gray[ys, xs]
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    # weighted brightness center relative to geometric center.
    weights = vals + 1e-4
    bx = float(np.sum(xs * weights) / np.sum(weights))
    by = float(np.sum(ys * weights) / np.sum(weights))
    h, w = gray.shape
    return (bx - cx) / max(w, 1), (by - cy) / max(h, 1)


def analyze_lighting(image_bgr: np.ndarray) -> Tuple[Dict[str, float], np.ndarray, Dict[str, int]]:
    gray = to_gray_float_bgr(image_bgr)
    h, w = gray.shape
    bbox = _largest_face_bbox(image_bgr)
    face_detected = bbox is not None
    if bbox is None:
        bbox = _center_proxy_bbox(image_bgr)
    x, y, bw, bh = bbox
    x2, y2 = min(w, x + bw), min(h, y + bh)

    face_mask = np.zeros((h, w), dtype=np.uint8)
    face_mask[y:y2, x:x2] = 1
    # Remove face area to create background mask, but avoid empty background.
    bg_mask = np.ones((h, w), dtype=np.uint8)
    pad_x, pad_y = int(bw * 0.25), int(bh * 0.25)
    bg_mask[max(0, y - pad_y):min(h, y2 + pad_y), max(0, x - pad_x):min(w, x2 + pad_x)] = 0
    if np.count_nonzero(bg_mask) < 100:
        bg_mask = 1 - face_mask

    fv = _illumination_vector(gray, face_mask)
    bv = _illumination_vector(gray, bg_mask)
    vec_diff = np.sqrt((fv[0] - bv[0]) ** 2 + (fv[1] - bv[1]) ** 2)
    direction_score = robust_norm(float(vec_diff), 0.015, 0.090)

    face_vals = gray[face_mask > 0]
    bg_vals = gray[bg_mask > 0]
    face_mean = float(np.mean(face_vals)) if face_vals.size else 0.0
    bg_mean = float(np.mean(bg_vals)) if bg_vals.size else face_mean
    brightness_mismatch = robust_norm(abs(face_mean - bg_mean), 0.10, 0.42)

    # Color temperature mismatch on B/R channels.
    bgr = image_bgr.astype(np.float32) / 255.0
    face_pixels = bgr[face_mask > 0]
    bg_pixels = bgr[bg_mask > 0]
    if face_pixels.size and bg_pixels.size:
        face_temp = float(np.mean(face_pixels[:, 2] - face_pixels[:, 0]))
        bg_temp = float(np.mean(bg_pixels[:, 2] - bg_pixels[:, 0]))
        color_temp_score = robust_norm(abs(face_temp - bg_temp), 0.07, 0.30)
    else:
        color_temp_score = 0.0

    # If no face detected, illumination is less reliable.
    raw_score = clamp01(0.45 * direction_score + 0.35 * brightness_mismatch + 0.20 * color_temp_score)
    score = raw_score if face_detected else raw_score * 0.55

    heat = np.zeros((h, w), dtype=np.float32)
    heat[y:y2, x:x2] = score
    # Add gradient inconsistency map.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = normalize_map(np.sqrt(gx ** 2 + gy ** 2))
    heat = np.maximum(heat, grad_mag * score * 0.5)

    return {
        "illumination_inconsistency": clamp01(score),
        "illumination_direction_mismatch": clamp01(direction_score),
        "brightness_mismatch": clamp01(brightness_mismatch),
        "color_temperature_mismatch": clamp01(color_temp_score),
        "face_detected": 1.0 if face_detected else 0.0,
    }, normalize_map(heat), {"x": x, "y": y, "w": x2 - x, "h": y2 - y}
