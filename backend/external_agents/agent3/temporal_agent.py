"""
DeepTrace AI — Agent 3: Temporal Consistency Inspector
------------------------------------------------------
A lightweight, real forensic temporal-analysis module for the BuildFest MVP.

It detects:
- frame-to-frame flicker
- optical-flow motion anomalies near the face boundary
- sharpness/focus mismatch between face and surrounding region
- suspicious frame timestamps

This module does NOT require GPU or heavy model downloads. It uses OpenCV,
NumPy, and scikit-image. It is designed to be integrated into the DeepTrace
FastAPI backend or tested standalone from VS Code.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

Frame = np.ndarray
BBox = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class TemporalAgentConfig:
    max_frames: int = 30
    resize_width: int = 480
    face_padding: float = 0.22
    min_face_size: int = 40
    suspicious_threshold: float = 0.48
    # Main score weighting. These sum to 1.0.
    optical_weight: float = 0.45
    flicker_weight: float = 0.35
    sharpness_weight: float = 0.20


class TemporalConsistencyAgent:
    """
    Agent 3 for DeepTrace AI.

    Usage:
        agent = TemporalConsistencyAgent()
        result = agent.analyze("path/to/video.mp4")

    For integration when another preprocessor already extracts frames:
        result = agent.analyze_frames(frames, fps=25.0, source_name="scan-123")
    """

    def __init__(self, config: Optional[TemporalAgentConfig] = None) -> None:
        self.config = config or TemporalAgentConfig()
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError("OpenCV Haar cascade failed to load.")

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def analyze(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Analyze an image or video file and return DeepTrace-compatible JSON."""
        start_time = time.time()
        path = Path(file_path)

        try:
            if not path.exists():
                raise FileNotFoundError(f"File does not exist: {path}")

            if self._looks_like_image(path):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError("Could not read image file.")
                result = self._analyze_image(frame, str(path))
            else:
                frames, fps, duration = self._extract_video_frames(path)
                if len(frames) < 2:
                    # Some files have video extensions but only one readable frame.
                    if len(frames) == 1:
                        result = self._analyze_image(frames[0], str(path))
                    else:
                        raise ValueError("Could not extract enough frames from video.")
                else:
                    result = self.analyze_frames(frames, fps=fps, source_name=str(path), duration=duration)

            result["processing_time"] = round(time.time() - start_time, 3)
            return result

        except Exception as exc:
            return self._error_result(exc, time.time() - start_time)

    def analyze_frames(
        self,
        frames: Sequence[Frame],
        fps: float = 25.0,
        source_name: str = "frames",
        duration: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Analyze already-extracted frames from a larger DeepTrace pipeline."""
        start_time = time.time()
        try:
            prepared = [self._resize_keep_aspect(f) for f in frames if f is not None]
            prepared = prepared[: self.config.max_frames]
            if len(prepared) < 2:
                if prepared:
                    return self._analyze_image(prepared[0], source_name)
                raise ValueError("No valid frames were provided.")

            face_boxes = self._detect_faces_for_frames(prepared)
            face_detection_rate = sum(1 for b in face_boxes if b is not None) / max(len(face_boxes), 1)
            resolved_boxes = self._fill_missing_bboxes(prepared, face_boxes)

            optical_pair_scores: List[float] = []
            flicker_pair_scores: List[float] = []
            pair_details: List[Dict[str, Any]] = []

            for i in range(len(prepared) - 1):
                f1, f2 = prepared[i], prepared[i + 1]
                bbox = resolved_boxes[i] or resolved_boxes[i + 1]
                if bbox is None:
                    bbox = self._center_face_like_box(f1)

                optical_score, optical_info = self._optical_flow_score(f1, f2, bbox)
                flicker_score, flicker_info = self._flicker_score(f1, f2, bbox)

                optical_pair_scores.append(optical_score)
                flicker_pair_scores.append(flicker_score)

                combined_pair_score = self._clip01(0.58 * optical_score + 0.42 * flicker_score)
                timestamp = round((i + 1) / max(fps, 1e-6), 3)
                pair_details.append(
                    {
                        "frame_index": i + 1,
                        "timestamp": timestamp,
                        "severity": round(combined_pair_score, 4),
                        "optical_flow": round(optical_score, 4),
                        "flicker": round(flicker_score, 4),
                        **optical_info,
                        **flicker_info,
                    }
                )

            sharpness_scores = [
                self._sharpness_inconsistency_score(frame, bbox)
                for frame, bbox in zip(prepared, resolved_boxes)
                if bbox is not None
            ]

            optical_flow_anomaly = self._robust_top_mean(optical_pair_scores)
            flickering_score = self._robust_top_mean(flicker_pair_scores)
            sharpness_inconsistency = self._robust_top_mean(sharpness_scores) if sharpness_scores else 0.25

            score = self._clip01(
                self.config.optical_weight * optical_flow_anomaly
                + self.config.flicker_weight * flickering_score
                + self.config.sharpness_weight * sharpness_inconsistency
            )

            # If face detection is poor, avoid overclaiming. The agent still works,
            # but the evidence is weaker because the face boundary is estimated.
            if face_detection_rate < 0.25:
                score = self._clip01(score * 0.82 + 0.08)

            suspicious_pairs = sorted(pair_details, key=lambda d: d["severity"], reverse=True)
            suspicious_pairs = [d for d in suspicious_pairs if d["severity"] >= self.config.suspicious_threshold][:5]
            suspicious_frames = [int(d["frame_index"]) for d in suspicious_pairs]
            suspicious_timestamps = [float(d["timestamp"]) for d in suspicious_pairs]

            evidence = {
                "optical_flow_anomaly": round(float(optical_flow_anomaly), 4),
                "flickering_score": round(float(flickering_score), 4),
                "sharpness_inconsistency": round(float(sharpness_inconsistency), 4),
                "suspicious_frames": suspicious_frames,
                "suspicious_timestamps": suspicious_timestamps,
                "frame_count_analyzed": len(prepared),
                "fps": round(float(fps), 3),
                "duration_seconds": round(float(duration), 3) if duration else None,
                "face_detection_rate": round(float(face_detection_rate), 4),
                "image_mode": False,
                "method": "OpenCV Farneback optical flow + SSIM flicker + Laplacian sharpness",
                "notes": self._build_notes(score, face_detection_rate, len(prepared)),
                "top_frame_anomalies": suspicious_pairs,
            }

            return {
                "agent_name": "temporal_stability",
                "score": round(float(score), 4),
                "evidence": evidence,
                "processing_time": round(time.time() - start_time, 3),
                "applicable": True,
                "error": None,
            }

        except Exception as exc:
            return self._error_result(exc, time.time() - start_time)

    # ---------------------------------------------------------------------
    # Image mode
    # ---------------------------------------------------------------------
    def _analyze_image(self, frame: Frame, source_name: str) -> Dict[str, Any]:
        start_time = time.time()
        frame = self._resize_keep_aspect(frame)
        bbox = self._detect_largest_face(frame) or self._center_face_like_box(frame)
        sharpness = self._sharpness_inconsistency_score(frame, bbox)

        # For a single image, temporal features do not apply. We still return
        # a DeepTrace-compatible result using sharpness/noise mismatch only.
        score = self._clip01(0.30 + 0.70 * sharpness)

        return {
            "agent_name": "temporal_stability",
            "score": round(float(score), 4),
            "evidence": {
                "optical_flow_anomaly": 0.0,
                "flickering_score": 0.0,
                "sharpness_inconsistency": round(float(sharpness), 4),
                "suspicious_frames": [],
                "suspicious_timestamps": [],
                "frame_count_analyzed": 1,
                "fps": None,
                "duration_seconds": None,
                "face_detection_rate": 1.0 if self._detect_largest_face(frame) else 0.0,
                "image_mode": True,
                "method": "Single-image Laplacian sharpness inconsistency fallback",
                "notes": [
                    "Image input: temporal optical-flow analysis is not applicable.",
                    "Score is based only on face/background sharpness mismatch.",
                ],
                "top_frame_anomalies": [],
            },
            "processing_time": round(time.time() - start_time, 3),
            "applicable": True,
            "error": None,
        }

    # ---------------------------------------------------------------------
    # Video extraction
    # ---------------------------------------------------------------------
    def _extract_video_frames(self, path: Path) -> Tuple[List[Frame], float, float]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError("Could not open video file. Check codec/format.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = float(total_frames / fps) if fps and total_frames else 0.0

        frames: List[Frame] = []
        max_frames = max(2, self.config.max_frames)

        if total_frames > 0:
            indices = np.linspace(0, max(total_frames - 1, 1), num=min(max_frames, total_frames), dtype=int)
            last_idx = -1
            for idx in indices:
                if idx == last_idx:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(self._resize_keep_aspect(frame))
                last_idx = idx
        else:
            # Fallback for streams/codecs where frame count is unavailable.
            step = max(int(round(fps)), 1)
            i = 0
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    frames.append(self._resize_keep_aspect(frame))
                i += 1

        cap.release()
        return frames, float(fps), duration

    # ---------------------------------------------------------------------
    # Face detection and masks
    # ---------------------------------------------------------------------
    def _detect_faces_for_frames(self, frames: Sequence[Frame]) -> List[Optional[BBox]]:
        return [self._detect_largest_face(frame) for frame in frames]

    def _detect_largest_face(self, frame: Frame) -> Optional[BBox]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(self.config.min_face_size, self.config.min_face_size),
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return self._pad_bbox((int(x), int(y), int(w), int(h)), frame.shape)

    def _fill_missing_bboxes(self, frames: Sequence[Frame], bboxes: Sequence[Optional[BBox]]) -> List[Optional[BBox]]:
        resolved: List[Optional[BBox]] = list(bboxes)
        last: Optional[BBox] = None
        for i, box in enumerate(resolved):
            if box is not None:
                last = box
            elif last is not None:
                resolved[i] = last
        next_box: Optional[BBox] = None
        for i in range(len(resolved) - 1, -1, -1):
            if resolved[i] is not None:
                next_box = resolved[i]
            elif next_box is not None:
                resolved[i] = next_box
        return resolved

    def _center_face_like_box(self, frame: Frame) -> BBox:
        h, w = frame.shape[:2]
        box_w = int(w * 0.42)
        box_h = int(h * 0.52)
        x = int((w - box_w) / 2)
        y = int(h * 0.18)
        return self._pad_bbox((x, y, box_w, box_h), frame.shape, padding=0.0)

    def _pad_bbox(self, bbox: BBox, shape: Tuple[int, ...], padding: Optional[float] = None) -> BBox:
        x, y, w, h = bbox
        pad = self.config.face_padding if padding is None else padding
        H, W = shape[:2]
        px, py = int(w * pad), int(h * pad)
        x1 = max(0, x - px)
        y1 = max(0, y - py)
        x2 = min(W, x + w + px)
        y2 = min(H, y + h + py)
        return int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))

    def _masks_from_bbox(self, frame_shape: Tuple[int, ...], bbox: BBox) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        H, W = frame_shape[:2]
        x, y, w, h = bbox
        face_mask = np.zeros((H, W), dtype=np.uint8)
        face_mask[y : y + h, x : x + w] = 1

        # Boundary ring around face region.
        kernel_size = max(5, int(min(w, h) * 0.08))
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        dilated = cv2.dilate(face_mask, kernel, iterations=1)
        eroded = cv2.erode(face_mask, kernel, iterations=1)
        boundary_mask = ((dilated - eroded) > 0).astype(np.uint8)
        interior_mask = eroded.astype(np.uint8)

        # Nearby surrounding region, not full background. This is more useful
        # for detecting compositing differences around the face.
        surround = ((dilated > 0) & (face_mask == 0)).astype(np.uint8)
        if np.sum(surround) < 25:
            surround = (1 - face_mask).astype(np.uint8)
        return interior_mask, boundary_mask, surround

    # ---------------------------------------------------------------------
    # Scores
    # ---------------------------------------------------------------------
    def _optical_flow_score(self, frame1: Frame, frame2: Frame, bbox: BBox) -> Tuple[float, Dict[str, Any]]:
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude, _angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        interior_mask, boundary_mask, surround_mask = self._masks_from_bbox(frame1.shape, bbox)

        interior = magnitude[interior_mask > 0]
        boundary = magnitude[boundary_mask > 0]
        surround = magnitude[surround_mask > 0]

        if len(interior) == 0 or len(boundary) == 0:
            return 0.25, {"flow_note": "insufficient_face_pixels"}

        interior_mean = float(np.mean(interior))
        boundary_mean = float(np.mean(boundary))
        surround_mean = float(np.mean(surround)) if len(surround) else float(np.median(magnitude))
        global_median = float(np.median(magnitude))
        boundary_var = float(np.var(boundary))

        # Deepfake composites often have abnormal movement at the face boundary,
        # compared with both the face interior and nearby surrounding region.
        mismatch_face = abs(boundary_mean - interior_mean) / (max(boundary_mean, interior_mean, 1e-6))
        mismatch_surround = abs(boundary_mean - surround_mean) / (max(boundary_mean, surround_mean, 1e-6))

        boundary_jump = max(0.0, boundary_mean - max(interior_mean, surround_mean))
        boundary_jump_norm = min(boundary_jump / (global_median + 0.75), 1.0)
        variance_norm = 1.0 - math.exp(-boundary_var / 4.0)

        score = self._clip01(0.38 * mismatch_face + 0.32 * mismatch_surround + 0.20 * boundary_jump_norm + 0.10 * variance_norm)

        return score, {
            "flow_boundary_mean": round(boundary_mean, 4),
            "flow_interior_mean": round(interior_mean, 4),
            "flow_surround_mean": round(surround_mean, 4),
        }

    def _flicker_score(self, frame1: Frame, frame2: Frame, bbox: BBox) -> Tuple[float, Dict[str, Any]]:
        crop1 = self._crop(frame1, bbox)
        crop2 = self._crop(frame2, bbox)
        crop1 = cv2.resize(crop1, (160, 160), interpolation=cv2.INTER_AREA)
        crop2 = cv2.resize(crop2, (160, 160), interpolation=cv2.INTER_AREA)

        gray1 = cv2.cvtColor(crop1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(crop2, cv2.COLOR_BGR2GRAY)

        lum_delta = abs(float(np.mean(gray1)) - float(np.mean(gray2))) / 35.0
        contrast_delta = abs(float(np.std(gray1)) - float(np.std(gray2))) / 30.0

        try:
            structure_change = 1.0 - float(ssim(gray1, gray2, data_range=255))
        except Exception:
            structure_change = float(np.mean(cv2.absdiff(gray1, gray2))) / 255.0

        hist1 = cv2.calcHist([crop1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist2 = cv2.calcHist([crop2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)
        hist_distance = 1.0 - float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL))
        hist_distance = max(0.0, min(hist_distance / 2.0, 1.0))

        score = self._clip01(0.32 * min(lum_delta, 1.0) + 0.18 * min(contrast_delta, 1.0) + 0.32 * min(structure_change * 2.2, 1.0) + 0.18 * hist_distance)

        return score, {
            "luminance_delta": round(min(lum_delta, 1.0), 4),
            "structure_change": round(min(structure_change * 2.2, 1.0), 4),
        }

    def _sharpness_inconsistency_score(self, frame: Frame, bbox: BBox) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_crop = self._crop(gray, bbox)

        # Surrounding region: expanded box minus face region.
        x, y, w, h = bbox
        H, W = gray.shape[:2]
        expand = int(max(w, h) * 0.25)
        x1, y1 = max(0, x - expand), max(0, y - expand)
        x2, y2 = min(W, x + w + expand), min(H, y + h + expand)
        surround = gray[y1:y2, x1:x2].copy()
        # Black out face in surround crop so it emphasizes neighboring pixels.
        fx1, fy1 = x - x1, y - y1
        surround[fy1 : fy1 + h, fx1 : fx1 + w] = 0
        surround_pixels = surround[surround > 0]

        if face_crop.size < 25 or surround_pixels.size < 25:
            return 0.25

        face_lap = float(cv2.Laplacian(face_crop, cv2.CV_64F).var())
        # Compute background sharpness on full surround image after masking; this
        # is not perfect but stable and fast.
        surround_lap = float(cv2.Laplacian(surround, cv2.CV_64F).var())

        ratio = (face_lap + 1.0) / (surround_lap + 1.0)
        log_ratio = abs(math.log(ratio, 2))
        return self._clip01(log_ratio / 2.3)

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def _build_notes(self, score: float, face_rate: float, frame_count: int) -> List[str]:
        notes: List[str] = []
        if frame_count < 8:
            notes.append("Short video: temporal confidence is reduced because few frames were available.")
        if face_rate < 0.25:
            notes.append("Face detection was weak; fallback center-region analysis was used for some frames.")
        if score >= 0.65:
            notes.append("High temporal suspicion: motion/flicker patterns were inconsistent across frames.")
        elif score >= 0.40:
            notes.append("Moderate temporal suspicion: some frame instability was observed.")
        else:
            notes.append("Low temporal suspicion: no strong frame-to-frame instability detected.")
        return notes

    def _looks_like_image(self, path: Path) -> bool:
        return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

    def _resize_keep_aspect(self, frame: Frame) -> Frame:
        h, w = frame.shape[:2]
        target_w = self.config.resize_width
        if w <= target_w:
            return frame.copy()
        scale = target_w / float(w)
        return cv2.resize(frame, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    def _crop(self, frame: Frame, bbox: BBox) -> Frame:
        x, y, w, h = bbox
        H, W = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        return frame[y1:y2, x1:x2]

    def _robust_top_mean(self, values: Sequence[float]) -> float:
        if not values:
            return 0.0
        arr = np.array(values, dtype=np.float32)
        arr = np.clip(arr, 0.0, 1.0)
        # Average the top 35% to catch short suspicious bursts without letting
        # one noisy frame fully control the score.
        k = max(1, int(math.ceil(len(arr) * 0.35)))
        top = np.sort(arr)[-k:]
        return float(np.mean(top))

    def _clip01(self, value: float) -> float:
        return float(max(0.0, min(1.0, value)))

    def _error_result(self, exc: Exception, elapsed: float) -> Dict[str, Any]:
        return {
            "agent_name": "temporal_stability",
            "score": 0.5,
            "evidence": {
                "optical_flow_anomaly": 0.0,
                "flickering_score": 0.0,
                "sharpness_inconsistency": 0.0,
                "suspicious_frames": [],
                "suspicious_timestamps": [],
                "frame_count_analyzed": 0,
                "image_mode": False,
                "method": "error_fallback",
                "notes": ["Agent failed gracefully; fusion engine should treat this as uncertain evidence."],
            },
            "processing_time": round(float(elapsed), 3),
            "applicable": False,
            "error": f"agent_failure: {type(exc).__name__}: {exc}",
        }


def result_to_pretty_json(result: Dict[str, Any]) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False)
