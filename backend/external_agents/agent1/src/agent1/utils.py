from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def clamp01(value: float) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_json_dump(data: Dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def is_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}


def is_image_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def read_image_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def resize_max(image: np.ndarray, max_side: int = 1280) -> np.ndarray:
    h, w = image.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return image
    scale = max_side / float(side)
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def extract_frames(path: str | Path, max_frames: int = 12) -> Tuple[List[np.ndarray], List[Optional[float]], str]:
    path = Path(path)
    if is_image_path(path):
        return [resize_max(read_image_bgr(path))], [None], "image"

    if not is_video_path(path):
        raise ValueError(f"Unsupported file type: {path.suffix}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if total_frames <= 0:
        # Fallback: sequential read first max_frames.
        frame_indices = list(range(max_frames))
    else:
        frame_indices = np.linspace(0, max(total_frames - 1, 0), num=min(max_frames, total_frames), dtype=int).tolist()

    frames: List[np.ndarray] = []
    timestamps: List[Optional[float]] = []

    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frames.append(resize_max(frame))
            timestamps.append(float(idx / fps) if fps > 0 else None)
    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames could be extracted from video.")
    return frames, timestamps, "video"


def crop_bbox(image: np.ndarray, bbox: Sequence[int], pad_ratio: float = 0.12) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad_ratio), int(bh * pad_ratio)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    if x2 <= x1 or y2 <= y1:
        return image.copy()
    return image[y1:y2, x1:x2].copy()


def bbox_area(bbox: Sequence[int]) -> int:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return max(0, x2 - x1) * max(0, y2 - y1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def normalize_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    norm = np.linalg.norm(v)
    if norm <= 1e-8:
        return v
    return v / norm


def laplacian_blur_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Low variance = blurry. Map around [40, 400] into 1..0.
    return clamp01(1.0 - (var - 40.0) / 360.0)


def safe_mean(values: Iterable[float], default: float = 0.0) -> float:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else default


def safe_std(values: Iterable[float], default: float = 0.0) -> float:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.std(vals)) if vals else default
