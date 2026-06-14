from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .features import ellipse_masks
from .utils import ensure_dir, crop_bbox


def save_face_crop(image: np.ndarray, bbox: Sequence[int], output_dir: str | Path) -> str:
    ensure_dir(output_dir)
    crop = crop_bbox(image, bbox, pad_ratio=0.14)
    out = Path(output_dir) / "agent1_face_crop.png"
    cv2.imwrite(str(out), crop)
    return str(out)


def save_landmark_overlay(image: np.ndarray, bbox: Sequence[int], landmarks: Optional[List[List[float]]], output_dir: str | Path) -> str:
    ensure_dir(output_dir)
    overlay = image.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 229, 255), 2)
    if landmarks:
        for p in landmarks:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < overlay.shape[1] and 0 <= y < overlay.shape[0]:
                cv2.circle(overlay, (x, y), 1, (232, 121, 249), -1)
    out = Path(output_dir) / "agent1_landmark_overlay.png"
    cv2.imwrite(str(out), overlay)
    return str(out)


def save_boundary_heatmap(image: np.ndarray, bbox: Sequence[int], boundary_score: float, output_dir: str | Path) -> str:
    ensure_dir(output_dir)
    inner, ring, outer = ellipse_masks(image.shape[:2], bbox)
    heat = np.zeros(image.shape[:2], dtype=np.float32)
    heat[ring > 0] = float(boundary_score)
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=9, sigmaY=9)
    colored = cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1) * 255), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.62, colored, 0.38, 0)
    out = Path(output_dir) / "agent1_boundary_heatmap.png"
    cv2.imwrite(str(out), overlay)
    return str(out)


def save_debug_overlay(image: np.ndarray, bbox: Sequence[int], score: float, verdict: str, artifacts: List[str], output_dir: str | Path) -> str:
    ensure_dir(output_dir)
    overlay = image.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = (113, 113, 248) if score >= 0.67 else (11, 152, 245) if score > 0.33 else (129, 185, 16)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
    label = f"Agent1 {verdict} | score={score:.2f}"
    cv2.putText(overlay, label, (max(5, x1), max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    y = max(50, y1 + 25)
    for a in artifacts[:4]:
        cv2.putText(overlay, f"- {a}", (max(5, x1), y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        y += 20
    out = Path(output_dir) / "agent1_debug_overlay.png"
    cv2.imwrite(str(out), overlay)
    return str(out)
