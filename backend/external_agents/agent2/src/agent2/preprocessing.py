from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .utils import resize_max

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}


def _load_image_bgr(path: str | Path, max_side: int = 1024) -> np.ndarray:
    # PIL handles EXIF orientation better than cv2.imread.
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.array(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return resize_max(bgr, max_side=max_side)


def _sample_video_frames(path: str | Path, max_frames: int = 12, max_side: int = 1024) -> Tuple[List[np.ndarray], List[float], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if total <= 0:
            # Fallback: read sequentially and sample every N frames.
            frames, timestamps = [], []
            idx = 0
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % max(1, int(fps)) == 0:
                    frames.append(resize_max(frame, max_side=max_side))
                    timestamps.append(idx / fps)
                idx += 1
            return frames, timestamps, fps

        sample_count = min(max_frames, total)
        positions = np.linspace(0, max(total - 1, 0), sample_count).astype(int)
        frames: List[np.ndarray] = []
        timestamps: List[float] = []
        for pos in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(resize_max(frame, max_side=max_side))
                timestamps.append(float(pos) / fps)
        return frames, timestamps, fps
    finally:
        cap.release()


def load_media(path: str | Path, max_frames: int = 12, max_side: int = 1024) -> Dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    ext = p.suffix.lower()
    if ext in IMAGE_EXTS:
        frame = _load_image_bgr(p, max_side=max_side)
        return {
            "file_type": "image",
            "frames": [frame],
            "timestamps": [None],
            "fps": None,
            "path": str(p),
            "mime_type": mimetypes.guess_type(str(p))[0] or "image/unknown",
        }
    if ext in VIDEO_EXTS:
        frames, timestamps, fps = _sample_video_frames(p, max_frames=max_frames, max_side=max_side)
        if not frames:
            raise ValueError("No readable frames found in video.")
        return {
            "file_type": "video",
            "frames": frames,
            "timestamps": timestamps,
            "fps": fps,
            "path": str(p),
            "mime_type": mimetypes.guess_type(str(p))[0] or "video/unknown",
        }
    raise ValueError(f"Unsupported file extension: {ext}")
