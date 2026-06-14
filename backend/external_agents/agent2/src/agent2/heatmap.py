from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from .utils import ensure_dir, normalize_map


def save_evidence_images(
    image_bgr: np.ndarray,
    heatmap: np.ndarray,
    fft_spectrum: np.ndarray,
    output_dir: str | Path,
) -> Dict[str, str]:
    out = ensure_dir(output_dir)
    heat = normalize_map(heatmap)
    heat_u8 = (heat * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 0.62, colored, 0.38, 0)

    heatmap_path = out / "agent2_heatmap.png"
    overlay_path = out / "agent2_overlay.png"
    original_path = out / "agent2_reference_frame.png"
    fft_path = out / "fft_spectrum.png"

    cv2.imwrite(str(heatmap_path), colored)
    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(original_path), image_bgr)

    fft_vis = normalize_map(fft_spectrum)
    fft_u8 = (fft_vis * 255).astype(np.uint8)
    if fft_u8.ndim == 2:
        fft_u8 = cv2.applyColorMap(fft_u8, cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(str(fft_path), fft_u8)

    return {
        "heatmap_path": str(heatmap_path),
        "overlay_path": str(overlay_path),
        "reference_frame_path": str(original_path),
        "fft_spectrum_path": str(fft_path),
    }
