from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def clamp01(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return 0.0
    return float(max(0.0, min(1.0, x)))


def sigmoid(x: float, midpoint: float = 0.0, steepness: float = 1.0) -> float:
    try:
        return float(1.0 / (1.0 + math.exp(-steepness * (x - midpoint))))
    except OverflowError:
        return 0.0 if x < midpoint else 1.0


def robust_norm(value: float, low: float, high: float) -> float:
    """Map [low, high] to [0, 1], clipped."""
    if high <= low:
        return 0.0
    return clamp01((float(value) - low) / (high - low))


def to_gray_float_bgr(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        gray = image_bgr
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    return gray


def resize_max(image: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / float(max(h, w))
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def image_to_base64_png(image_bgr: np.ndarray) -> str:
    import base64
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def percentile_clip(arr: np.ndarray, low: float = 1, high: float = 99) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [low, high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
    if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)
