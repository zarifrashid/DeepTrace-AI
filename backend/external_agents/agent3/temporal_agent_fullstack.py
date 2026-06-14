"""
DeepTrace AI — Agent 3 FULL STACK Temporal Consistency Inspector
================================================================

This version intentionally uses the stack requested for the research / final integration path:
- OpenCV + NumPy + SSIM + Laplacian = deterministic temporal forensics
- MediaPipe Face Mesh = facial landmark jitter / stability over time
- PyTorch + Transformers = VideoMAE / TimeSformer deep video classifier
- Upgrade v2 = localized temporal window scan + mouth-motion landmark irregularity + robust fusion
- Upgrade v3 = face-ROI temporal analysis + optional face-crop transformer evidence + confidence calibration

Important architecture note:
- WhisperX and Wav2Lip are NOT temporal stability tools. They belong to Agent 4
  Audio-Visual Sync Inspector. This package includes audio_visual_agent4_experimental.py
  so your team can integrate them separately without corrupting Agent 3's purpose.

Default deep model:
- Vansh180/VideoMae-ffc23-deepfake-detector
  A VideoMAE model fine-tuned for real/deepfake video classification.

You can still pass any TimeSformer / VideoMAE model id, but if labels do not contain
real/fake/deepfake, the model output is recorded as evidence and not treated as a fake score.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from temporal_agent import TemporalConsistencyAgent, TemporalAgentConfig, result_to_pretty_json

Frame = np.ndarray


DEFAULT_DEEPFAKE_VIDEOMAE_MODEL = "Vansh180/VideoMae-ffc23-deepfake-detector"


@dataclass
class FullStackTemporalConfig:
    max_frames: int = 30
    resize_width: int = 480
    num_deep_frames: int = 16
    deep_model_id: str = DEFAULT_DEEPFAKE_VIDEOMAE_MODEL
    deep_model_type: str = "videomae"  # videomae | timesformer | auto, currently informational

    # Global evidence weights used for the old linear score.
    base_weight: float = 0.40
    mediapipe_weight: float = 0.25
    deep_model_weight: float = 0.35

    # Upgrade v2/V3: modern AI videos can hide artifacts in only a short segment.
    # We therefore scan several local windows and fuse the peak local evidence
    # with the global score. This is closer to forensic review than one averaged pass.
    robust_fusion: bool = True
    scan_windows: int = 5
    local_window_frames: int = 24
    local_window_seconds: float = 2.5
    local_window_weight: float = 0.25
    evidence_peak_weight: float = 0.15

    # Upgrade v3: focus on the face/mouth region instead of only full-frame cues.
    # This catches modern AI clips where the full frame is smooth but the face ROI
    # has subtle sharpness/flicker/landmark inconsistency.
    face_roi_weight: float = 0.12
    face_crop_transformer: bool = True
    face_crop_transformer_min_gain: float = 0.04
    max_local_windows_total: int = 12

    require_deep_model: bool = True
    require_mediapipe: bool = True


class FullStackTemporalConsistencyAgent:
    """Agent 3 with OpenCV + MediaPipe + VideoMAE/TimeSformer deep video model."""

    def __init__(self, config: Optional[FullStackTemporalConfig] = None) -> None:
        self.config = config or FullStackTemporalConfig()
        self.base_agent = TemporalConsistencyAgent(
            TemporalAgentConfig(max_frames=self.config.max_frames, resize_width=self.config.resize_width)
        )
        self._processor = None
        self._model = None
        self._device = "cpu"

    def analyze(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Analyze a file with the upgraded Agent 3 V3 pipeline.

        V1 used a single global pass. V2 added local-window fusion. V3 adds
        face-ROI temporal evidence, optional face-crop transformer evidence,
        overlapping/adaptive local windows, and confidence/uncertainty.
        """
        start = time.time()
        path = Path(file_path)

        try:
            base_result = self.base_agent.analyze(path)
            base_score = float(base_result.get("score", 0.5))
            evidence = dict(base_result.get("evidence", {}))
            frames, fps, duration = self._extract_frames(path)

            score_parts: List[Tuple[str, float, float]] = [("opencv_temporal_forensics", base_score, self.config.base_weight)]
            full_layers: Dict[str, Any] = {
                "opencv_temporal_forensics": {
                    "score": round(base_score, 4),
                    "method": evidence.get("method", "OpenCV Farneback optical flow + SSIM flicker + Laplacian sharpness"),
                }
            }
            errors: List[str] = []

            mp_score, mp_info = self._mediapipe_face_mesh_score(frames)
            full_layers["mediapipe_face_mesh"] = mp_info
            if mp_score is not None:
                score_parts.append(("mediapipe_face_mesh", mp_score, self.config.mediapipe_weight))
            elif self.config.require_mediapipe:
                errors.append(f"MediaPipe required but unavailable: {mp_info.get('reason')}")

            face_roi_score, face_roi_info, face_crops = self._face_roi_temporal_score(frames)
            full_layers["face_roi_temporal_forensics"] = face_roi_info
            if face_roi_score is not None:
                # Low weight: helps catch face-local artifacts without overclaiming.
                score_parts.append(("face_roi_temporal_forensics", face_roi_score, self.config.face_roi_weight))

            deep_score, deep_info = self._transformer_video_score(frames, analysis_region="full_frame")
            full_layers["transformer_video_model"] = deep_info
            if deep_score is not None:
                score_parts.append(("transformer_video_model", deep_score, self.config.deep_model_weight))
            elif self.config.require_deep_model:
                errors.append(f"Deep video model required but unavailable/unusable: {deep_info.get('reason')}")

            face_deep_score = None
            if self.config.face_crop_transformer and face_crops:
                face_deep_score, face_deep_info = self._transformer_video_score(face_crops, analysis_region="face_crop")
                full_layers["face_crop_transformer_model"] = face_deep_info
                # Use face-crop transformer as an assistive signal only when it is higher
                # than full-frame evidence. This avoids punishing real videos when a
                # full-frame classifier is already confident real.
                if face_deep_score is not None and (deep_score is None or face_deep_score >= float(deep_score) + self.config.face_crop_transformer_min_gain):
                    score_parts.append(("face_crop_transformer_model", face_deep_score, self.config.face_roi_weight))
            else:
                full_layers["face_crop_transformer_model"] = {
                    "available": False,
                    "reason": "disabled_or_no_face_crops",
                }

            legacy_linear_score, weights = self._weighted_average(score_parts)

            local_scan = self._localized_window_scan(path) if self.config.robust_fusion else {
                "enabled": False,
                "reason": "robust_fusion_disabled",
                "peak_score": None,
                "top_windows": [],
            }
            score, robust_info = self._robust_fusion_v2(
                legacy_score=legacy_linear_score,
                score_parts=score_parts,
                local_scan=local_scan,
                evidence=evidence,
                full_layers=full_layers,
            )
            score = round(float(score), 4)

            evidence["full_stack_enabled"] = True
            evidence["agent3_upgrade_v2"] = True
            evidence["agent3_upgrade_v3"] = True
            evidence["legacy_linear_score"] = round(float(legacy_linear_score), 4)
            evidence["robust_fusion"] = robust_info
            evidence["localized_window_scan"] = local_scan
            evidence["full_stack_layers"] = full_layers
            evidence["full_stack_weighting"] = weights
            evidence["frames_for_deep_model"] = self.config.num_deep_frames
            evidence["deep_model_id"] = self.config.deep_model_id
            confidence_info = self._confidence_calibration(score, evidence, full_layers, local_scan)
            evidence["confidence_calibration"] = confidence_info
            evidence["notes"] = evidence.get("notes", []) + self._notes(score, full_layers, errors, local_scan)

            return {
                "agent_name": "temporal_stability_fullstack_v3",
                "score": score,
                "confidence": confidence_info.get("confidence"),
                "uncertainty": confidence_info.get("uncertainty"),
                "evidence": evidence,
                "processing_time": round(time.time() - start, 3),
                "applicable": bool(base_result.get("applicable", True)),
                "error": "; ".join(errors) if errors else base_result.get("error"),
            }
        except Exception as exc:
            # Ensure a single unexpected failure anywhere in the full-stack
            # pipeline (frame extraction, MediaPipe, deep model, fusion, etc.)
            # always returns a well-formed, non-applicable result instead of
            # propagating and aborting the whole agent run.
            error_result = self.base_agent._error_result(exc, time.time() - start)
            error_result["agent_name"] = "temporal_stability_fullstack_v3"
            return error_result

    # ------------------------------------------------------------------
    # Frame extraction
    # ------------------------------------------------------------------
    def _extract_frames(self, path: Path) -> Tuple[List[Frame], float, float]:
        image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        if path.suffix.lower() in image_exts:
            frame = cv2.imread(str(path))
            if frame is not None:
                return [self.base_agent._resize_keep_aspect(frame)], 1.0, 0.0
            return [], 0.0, 0.0

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                return [], 0.0, 0.0
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = total / fps if fps else 0.0
            n = max(2, min(self.config.max_frames, total if total > 0 else self.config.max_frames))
            idxs = np.linspace(0, max(total - 1, 1), n).astype(int) if total > 0 else np.arange(n)
            frames: List[Frame] = []
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(self.base_agent._resize_keep_aspect(frame))
            return frames, fps, duration
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # MediaPipe Face Mesh
    # ------------------------------------------------------------------
    def _mediapipe_face_mesh_score(self, frames: Sequence[Frame]) -> Tuple[Optional[float], Dict[str, Any]]:
        if not frames:
            return None, {"available": False, "reason": "no_frames"}
        try:
            import mediapipe as mp  # type: ignore
        except Exception as exc:
            return None, {"available": False, "reason": f"mediapipe_import_failed: {exc}"}

        try:
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            # Key regions: eyes, nose, lips, chin, side face anchors.
            selected = [33, 133, 362, 263, 1, 4, 13, 14, 61, 291, 152, 234, 454]
            series: List[np.ndarray] = []
            detected = 0
            for frame in frames[: self.config.max_frames]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if not res.multi_face_landmarks:
                    continue
                detected += 1
                lm = res.multi_face_landmarks[0].landmark
                face_width = abs(lm[234].x - lm[454].x) if len(lm) > 454 else 1.0
                face_width = max(face_width, 1e-4)
                pts = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in selected], dtype=np.float32) / face_width
                series.append(pts)

            detection_rate = detected / max(len(frames), 1)
            if len(series) < 3:
                return None, {
                    "available": True,
                    "detection_rate": round(detection_rate, 4),
                    "reason": "not_enough_face_mesh_frames",
                }

            arr = np.stack(series, axis=0)  # T, P, 3
            motion = np.linalg.norm(np.diff(arr, axis=0), axis=2)  # T-1, P
            mean_motion = float(np.mean(motion))
            jitter_std = float(np.percentile(np.std(motion, axis=0), 90))
            # If jitter std is high relative to normal motion, facial landmarks are unstable.
            instability_ratio = jitter_std / (mean_motion + 1e-6)
            overall_score = float(np.clip((instability_ratio - 0.35) / 1.25, 0.0, 1.0))

            # Upgrade v2/V3: mouth-region temporal irregularity. This is a lightweight,
            # explainable approximation inspired by LipForensics-style reasoning.
            # It is NOT a replacement for the real LipForensics model, but it catches
            # unnatural lip/mouth landmark jitter better than a single generic mesh score.
            mouth_cols = [6, 7, 8, 9]  # selected-list positions for lips/mouth anchors
            mouth_motion = motion[:, mouth_cols] if motion.shape[1] > max(mouth_cols) else motion
            mouth_mean_motion = float(np.mean(mouth_motion))
            mouth_jitter_std = float(np.percentile(np.std(mouth_motion, axis=0), 90))
            mouth_instability_ratio = mouth_jitter_std / (mouth_mean_motion + 1e-6)
            mouth_score = float(np.clip((mouth_instability_ratio - 0.40) / 1.15, 0.0, 1.0))

            score = float(np.clip(max(overall_score, 0.85 * mouth_score), 0.0, 1.0))
            return score, {
                "available": True,
                "score": round(score, 4),
                "detection_rate": round(detection_rate, 4),
                "frames_used": len(series),
                "mean_landmark_motion": round(mean_motion, 6),
                "landmark_jitter_std_p90": round(jitter_std, 6),
                "instability_ratio": round(instability_ratio, 4),
                "mouth_motion_irregularity": {
                    "score": round(mouth_score, 4),
                    "mean_motion": round(mouth_mean_motion, 6),
                    "jitter_std_p90": round(mouth_jitter_std, 6),
                    "instability_ratio": round(mouth_instability_ratio, 4),
                    "meaning": "Lightweight LipForensics-inspired cue: higher value means mouth landmarks move irregularly over time."
                },
                "meaning": "Higher score means face landmarks jitter inconsistently across time.",
            }
        except Exception as exc:
            return None, {"available": False, "reason": f"mediapipe_runtime_failed: {exc}"}

    # ------------------------------------------------------------------
    # Upgrade v3: face ROI temporal forensics
    # ------------------------------------------------------------------
    def _face_roi_temporal_score(self, frames: Sequence[Frame]) -> Tuple[Optional[float], Dict[str, Any], List[Frame]]:
        """Analyze only the face crop across time.

        Full-frame analysis can miss modern AI artifacts because the background may be
        smooth and dominate the signal. This V3 cue tracks the face region, compares
        face-crop structure/sharpness/luminance over time, and returns cropped frames
        that can optionally be sent to the VideoMAE classifier.
        """
        if len(frames) < 2:
            return None, {"available": False, "reason": "not_enough_frames"}, []
        try:
            from skimage.metrics import structural_similarity as ssim  # type: ignore
        except Exception:
            ssim = None  # type: ignore

        face_crops: List[Frame] = []
        bboxes: List[Optional[Tuple[int, int, int, int]]] = []
        try:
            bboxes = self._mediapipe_face_bboxes(frames)
        except Exception:
            bboxes = [None] * len(frames)

        # Fallback to OpenCV Haar/corner-center detection already used by the base agent.
        for frame, bbox in zip(frames, bboxes):
            if bbox is None:
                try:
                    detected = self.base_agent._detect_faces_for_frames([frame])
                    bbox = detected[0] if detected else None
                except Exception:
                    bbox = None
            if bbox is None:
                try:
                    bbox = self.base_agent._center_face_like_box(frame)
                except Exception:
                    bbox = None
            if bbox is None:
                continue
            crop = self._crop_with_margin(frame, bbox, margin=0.32)
            if crop is not None and crop.size > 0 and min(crop.shape[:2]) >= 32:
                face_crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA))

        if len(face_crops) < 3:
            return None, {
                "available": True,
                "reason": "not_enough_face_roi_frames",
                "face_crops_used": len(face_crops),
            }, face_crops

        flickers: List[float] = []
        luminance_deltas: List[float] = []
        sharpness_values: List[float] = []
        for crop in face_crops:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        for a, b in zip(face_crops[:-1], face_crops[1:]):
            ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
            if ssim is not None:
                try:
                    sim = float(ssim(ga, gb, data_range=255))
                    flicker = self._clip01((1.0 - sim) * 2.4)
                except Exception:
                    flicker = self._clip01(float(np.mean(cv2.absdiff(ga, gb))) / 45.0)
            else:
                flicker = self._clip01(float(np.mean(cv2.absdiff(ga, gb))) / 45.0)
            flickers.append(flicker)
            luminance_deltas.append(self._clip01(abs(float(np.mean(ga)) - float(np.mean(gb))) / 28.0))

        sharp_arr = np.array(sharpness_values, dtype=np.float32)
        sharp_ratio = float(np.std(sharp_arr) / (np.mean(sharp_arr) + 1e-6))
        sharpness_instability = self._clip01(sharp_ratio / 1.15)
        roi_flicker = self.base_agent._robust_top_mean(flickers)
        roi_luminance = self.base_agent._robust_top_mean(luminance_deltas)
        score = self._clip01(0.48 * roi_flicker + 0.37 * sharpness_instability + 0.15 * roi_luminance)

        return score, {
            "available": True,
            "score": round(float(score), 4),
            "face_crops_used": len(face_crops),
            "roi_flicker_score": round(float(roi_flicker), 4),
            "roi_sharpness_instability": round(float(sharpness_instability), 4),
            "roi_luminance_instability": round(float(roi_luminance), 4),
            "meaning": "V3 face-crop temporal analysis: higher score means the face region changes unnaturally over time.",
        }, face_crops

    def _mediapipe_face_bboxes(self, frames: Sequence[Frame]) -> List[Optional[Tuple[int, int, int, int]]]:
        try:
            import mediapipe as mp  # type: ignore
        except Exception:
            return [None] * len(frames)
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
        out: List[Optional[Tuple[int, int, int, int]]] = []
        for frame in frames[: self.config.max_frames]:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if not res.multi_face_landmarks:
                    out.append(None)
                    continue
                H, W = frame.shape[:2]
                lm = res.multi_face_landmarks[0].landmark
                xs = np.array([p.x for p in lm], dtype=np.float32)
                ys = np.array([p.y for p in lm], dtype=np.float32)
                x1, x2 = float(np.min(xs)) * W, float(np.max(xs)) * W
                y1, y2 = float(np.min(ys)) * H, float(np.max(ys)) * H
                out.append((int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))))
            except Exception:
                out.append(None)
        if len(out) < len(frames):
            out.extend([None] * (len(frames) - len(out)))
        return out

    def _crop_with_margin(self, frame: Frame, bbox: Tuple[int, int, int, int], margin: float = 0.28) -> Optional[Frame]:
        x, y, w, h = bbox
        H, W = frame.shape[:2]
        pad_x = int(w * margin)
        pad_y = int(h * margin)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(W, x + w + pad_x)
        y2 = min(H, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    # ------------------------------------------------------------------
    # VideoMAE / TimeSformer through Hugging Face
    # ------------------------------------------------------------------
    def _transformer_video_score(self, frames: Sequence[Frame], analysis_region: str = "full_frame") -> Tuple[Optional[float], Dict[str, Any]]:
        if not frames:
            return None, {"available": False, "reason": "no_frames"}
        try:
            import torch  # type: ignore
            from PIL import Image  # type: ignore
            from transformers import AutoImageProcessor, AutoModelForVideoClassification  # type: ignore
        except Exception as exc:
            return None, {"available": False, "reason": f"torch_transformers_import_failed: {exc}"}

        try:
            if self._model is None or self._processor is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                self._processor = AutoImageProcessor.from_pretrained(self.config.deep_model_id)
                self._model = AutoModelForVideoClassification.from_pretrained(self.config.deep_model_id)
                self._model.to(self._device)
                self._model.eval()

            selected = self._select_frames(frames, self.config.num_deep_frames)
            pil_frames = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in selected]

            # Robust processor call: VideoMAE/TimeSformer processors generally accept a list of frames.
            try:
                inputs = self._processor(pil_frames, return_tensors="pt")
            except TypeError:
                inputs = self._processor(videos=pil_frames, return_tensors="pt")

            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self._model(**inputs)
                probs = torch.softmax(out.logits, dim=-1)[0].detach().cpu().numpy()

            id2label_raw = getattr(self._model.config, "id2label", {}) or {}
            labels = {int(k): str(v).lower() for k, v in id2label_raw.items()}
            if not labels:
                labels = {i: f"label_{i}" for i in range(len(probs))}

            fake_terms = ["fake", "deepfake", "manipulated", "forged", "synthetic"]
            real_terms = ["real", "authentic", "original"]
            fake_idxs = [i for i, label in labels.items() if any(term in label for term in fake_terms)]
            real_idxs = [i for i, label in labels.items() if any(term in label for term in real_terms)]

            ranked = sorted(
                [{"index": int(i), "label": labels.get(int(i), str(i)), "probability": float(probs[int(i)])} for i in range(len(probs))],
                key=lambda x: x["probability"],
                reverse=True,
            )[:5]

            if fake_idxs:
                fake_probability = float(max(probs[i] for i in fake_idxs))
                real_probability = float(max(probs[i] for i in real_idxs)) if real_idxs else None
                return fake_probability, {
                    "available": True,
                    "analysis_region": analysis_region,
                    "model_id": self.config.deep_model_id,
                    "model_type": self.config.deep_model_type,
                    "device": self._device,
                    "frames_used": len(pil_frames),
                    "fake_probability": round(fake_probability, 4),
                    "real_probability": round(real_probability, 4) if real_probability is not None else None,
                    "score": round(fake_probability, 4),
                    "top_predictions": ranked,
                    "labels": labels,
                }

            return None, {
                "available": True,
                "analysis_region": analysis_region,
                "model_id": self.config.deep_model_id,
                "model_type": self.config.deep_model_type,
                "device": self._device,
                "frames_used": len(pil_frames),
                "top_predictions": ranked,
                "labels": labels,
                "reason": "Model loaded, but labels do not include fake/deepfake/real/authentic. Output recorded but not fused as a deepfake score.",
            }
        except Exception as exc:
            return None, {"available": False, "reason": f"transformer_video_model_failed: {exc}"}

    def _select_frames(self, frames: Sequence[Frame], n: int) -> List[Frame]:
        if len(frames) <= n:
            selected = list(frames)
        else:
            idxs = np.linspace(0, len(frames) - 1, n).astype(int)
            selected = [frames[int(i)] for i in idxs]
        return selected

    # ------------------------------------------------------------------
    # Upgrade v2/V3: localized temporal scan + robust fusion
    # ------------------------------------------------------------------
    def _localized_window_scan(self, path: Path) -> Dict[str, Any]:
        """Scan several short local windows to catch artifacts hidden in one segment.

        Modern generators can be smooth on average but still glitch briefly. A single
        global sample can dilute that evidence. This scan uses OpenCV + MediaPipe only
        for speed; the transformer remains global by default because running it on
        every window is slow on CPU.
        """
        try:
            windows = self._extract_local_windows(path)
            if not windows:
                return {"enabled": True, "windows_analyzed": 0, "peak_score": None, "top_windows": []}

            scored: List[Dict[str, Any]] = []
            for item in windows:
                frames = item["frames"]
                if len(frames) < 2:
                    continue
                base = self.base_agent.analyze_frames(
                    frames,
                    fps=float(item.get("fps") or 25.0),
                    source_name=f"local_window_{item.get('start_sec')}_{item.get('end_sec')}",
                    duration=float(item.get("duration_sec") or 0.0),
                )
                base_score = float(base.get("score", 0.0))
                base_ev = base.get("evidence", {}) or {}
                mp_score, mp_info = self._mediapipe_face_mesh_score(frames)

                if mp_score is not None:
                    local_score = self._clip01(0.68 * base_score + 0.32 * float(mp_score))
                else:
                    local_score = base_score

                # Artifact spike: brief strong flicker/sharpness/landmark evidence should not be averaged away.
                spike = max(
                    float(base_ev.get("flickering_score") or 0.0),
                    float(base_ev.get("sharpness_inconsistency") or 0.0),
                    float(mp_score or 0.0),
                )
                if spike >= 0.80:
                    local_score = self._clip01(local_score + 0.05)

                scored.append({
                    "window_index": int(item["window_index"]),
                    "start_sec": round(float(item["start_sec"]), 3),
                    "end_sec": round(float(item["end_sec"]), 3),
                    "score": round(float(local_score), 4),
                    "opencv_score": round(float(base_score), 4),
                    "mediapipe_score": round(float(mp_score), 4) if mp_score is not None else None,
                    "optical_flow_anomaly": base_ev.get("optical_flow_anomaly"),
                    "flickering_score": base_ev.get("flickering_score"),
                    "sharpness_inconsistency": base_ev.get("sharpness_inconsistency"),
                    "suspicious_timestamps": base_ev.get("suspicious_timestamps", []),
                    "mediapipe": mp_info,
                })

            scored.sort(key=lambda x: float(x["score"]), reverse=True)
            scores = [float(x["score"]) for x in scored]
            peak = max(scores) if scores else None
            p90 = float(np.percentile(scores, 90)) if scores else None
            return {
                "enabled": True,
                "method": "short-window OpenCV + MediaPipe scan to catch localized temporal artifacts",
                "windows_analyzed": len(scored),
                "peak_score": round(float(peak), 4) if peak is not None else None,
                "p90_score": round(float(p90), 4) if p90 is not None else None,
                "top_windows": scored[:3],
            }
        except Exception as exc:
            return {"enabled": True, "windows_analyzed": 0, "peak_score": None, "top_windows": [], "error": str(exc)}

    def _extract_local_windows(self, path: Path) -> List[Dict[str, Any]]:
        image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        if path.suffix.lower() in image_exts:
            return []

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                return []
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 2:
                return []

            window_span = int(max(self.config.local_window_frames, round(fps * self.config.local_window_seconds)))
            window_span = min(window_span, total)
            n_windows = max(1, min(int(self.config.scan_windows), total))
            if total <= window_span:
                starts = [0]
            else:
                # V3: overlapping/adaptive windows catch short artifacts better than
                # only evenly spaced non-overlapping windows. The cap prevents CPU blow-up.
                base_starts = np.linspace(0, total - window_span, num=n_windows).astype(int).tolist()
                step = max(1, int(window_span * 0.50))
                overlap_starts = list(range(0, max(total - window_span + 1, 1), step))
                starts = sorted(set(base_starts + overlap_starts))[: self.config.max_local_windows_total]

            windows: List[Dict[str, Any]] = []
            for w_i, start_idx in enumerate(starts):
                end_idx = min(total - 1, int(start_idx) + window_span - 1)
                idxs = np.linspace(int(start_idx), int(end_idx), num=min(self.config.local_window_frames, end_idx - int(start_idx) + 1)).astype(int)
                frames: List[Frame] = []
                last = -1
                for idx in idxs:
                    if int(idx) == last:
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        frames.append(self.base_agent._resize_keep_aspect(frame))
                    last = int(idx)
                if len(frames) >= 2:
                    windows.append({
                        "window_index": w_i,
                        "start_sec": int(start_idx) / max(fps, 1e-6),
                        "end_sec": int(end_idx) / max(fps, 1e-6),
                        "duration_sec": (int(end_idx) - int(start_idx) + 1) / max(fps, 1e-6),
                        "fps": fps,
                        "frames": frames,
                    })
            return windows
        finally:
            cap.release()

    def _robust_fusion_v2(
        self,
        legacy_score: float,
        score_parts: List[Tuple[str, float, float]],
        local_scan: Dict[str, Any],
        evidence: Dict[str, Any],
        full_layers: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """Modernized fusion for Agent 3.

        The old score is kept as legacy_linear_score. V3 adds:
        - local peak evidence from short windows;
        - explainable evidence peak safeguard;
        - small artifact boosts for very strong landmark/sharpness/flicker cues;
        - conservative clamping to avoid turning every smooth AI video into fake.
        """
        legacy_score = float(legacy_score)
        local_peak = local_scan.get("peak_score")
        local_peak_f = float(local_peak) if local_peak is not None else legacy_score

        layer_scores = [float(score) for _name, score, _weight in score_parts]
        explainable_scores = [legacy_score]
        explainable_scores.extend(layer_scores)
        for key in ("optical_flow_anomaly", "flickering_score", "sharpness_inconsistency"):
            try:
                explainable_scores.append(float(evidence.get(key) or 0.0))
            except Exception:
                pass
        mp = full_layers.get("mediapipe_face_mesh", {}) or {}
        try:
            explainable_scores.append(float(mp.get("score") or 0.0))
        except Exception:
            pass
        face_roi = full_layers.get("face_roi_temporal_forensics", {}) or {}
        try:
            explainable_scores.append(float(face_roi.get("score") or 0.0))
        except Exception:
            pass
        face_deep = full_layers.get("face_crop_transformer_model", {}) or {}
        try:
            explainable_scores.append(float(face_deep.get("fake_probability") or face_deep.get("score") or 0.0))
        except Exception:
            pass
        try:
            mouth_score = float((mp.get("mouth_motion_irregularity") or {}).get("score") or 0.0)
            explainable_scores.append(mouth_score)
        except Exception:
            mouth_score = 0.0

        evidence_peak = max(explainable_scores) if explainable_scores else legacy_score

        fused = (
            (1.0 - self.config.local_window_weight - self.config.evidence_peak_weight) * legacy_score
            + self.config.local_window_weight * local_peak_f
            + self.config.evidence_peak_weight * evidence_peak
        )

        boost_reasons: List[str] = []
        sharp = float(evidence.get("sharpness_inconsistency") or 0.0)
        flicker = float(evidence.get("flickering_score") or 0.0)
        mp_score = float(mp.get("score") or 0.0)
        face_roi_score = float(face_roi.get("score") or 0.0)

        if mp_score >= 0.85:
            fused += 0.045
            boost_reasons.append("very_high_landmark_jitter")
        if sharp >= 0.80:
            fused += 0.035
            boost_reasons.append("very_high_sharpness_inconsistency")
        if flicker >= 0.70:
            fused += 0.025
            boost_reasons.append("strong_flicker")
        if local_peak_f >= 0.65 and local_peak_f - legacy_score >= 0.12:
            fused += 0.035
            boost_reasons.append("localized_temporal_artifact_peak")
        if face_roi_score >= 0.70:
            fused += 0.025
            boost_reasons.append("face_roi_temporal_instability")

        # Keep moderate evidence moderate unless at least one robust cue supports escalation.
        robust_high_cue = evidence_peak >= 0.80 or local_peak_f >= 0.70 or mp_score >= 0.85 or sharp >= 0.80 or face_roi_score >= 0.70
        if not robust_high_cue:
            # Without a robust high-confidence cue, the fused score should not
            # drift far above the legacy linear score just because of local-window
            # or evidence-peak terms / small artifact boosts. Previously this was
            # `min(fused, max(legacy_score + 0.08, 0.58))`, which imposed an
            # artificial 0.58 floor on the cap: even videos with a very low
            # legacy_score (e.g. 0.10) could be pushed all the way up to 0.58 by
            # boosts/local peaks alone, landing just under the 0.60 high_suspicion
            # boundary without robust supporting evidence. The cap now tracks
            # legacy_score + 0.08 directly, so weak-evidence videos stay close to
            # their legacy score, while strong-evidence videos (robust_high_cue)
            # are still allowed to rise (capped at 0.82 below).
            fused = min(fused, legacy_score + 0.08)
        else:
            fused = min(fused, 0.82)

        fused = self._clip01(fused)

        legacy_weight = 1.0 - self.config.local_window_weight - self.config.evidence_peak_weight
        final_score_formula = (
            f"{legacy_weight:.2f}*legacy + {self.config.local_window_weight:.2f}*localized_peak "
            f"+ {self.config.evidence_peak_weight:.2f}*evidence_peak + conservative artifact boosts"
        )

        return fused, {
            "version": "agent3_temporal_fusion_v3",
            "legacy_linear_score": round(legacy_score, 4),
            "localized_peak_score": round(local_peak_f, 4),
            "explainable_evidence_peak": round(float(evidence_peak), 4),
            "final_score_formula": final_score_formula,
            "boost_reasons": boost_reasons,
            "why": "Modern AI videos can hide artifacts in short intervals or only in the face region; v3 preserves local peaks, face-ROI evidence, and robust explainable cues instead of averaging everything away.",
        }

    def _confidence_calibration(self, score: float, evidence: Dict[str, Any], layers: Dict[str, Any], local_scan: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate confidence/uncertainty from agreement between evidence layers.

        This is not a statistical guarantee. It is a practical calibration signal for
        the report: agreement between OpenCV, MediaPipe, face-ROI, local windows, and
        transformer evidence increases confidence; disagreement increases uncertainty.
        """
        candidates: List[float] = []
        for layer_name in ("opencv_temporal_forensics", "mediapipe_face_mesh", "face_roi_temporal_forensics", "transformer_video_model", "face_crop_transformer_model"):
            layer = layers.get(layer_name) or {}
            val = layer.get("score")
            if val is None:
                val = layer.get("fake_probability")
            try:
                if val is not None:
                    candidates.append(float(val))
            except Exception:
                pass
        if local_scan.get("peak_score") is not None:
            try:
                candidates.append(float(local_scan.get("peak_score")))
            except Exception:
                pass
        if not candidates:
            return {"confidence": 0.35, "uncertainty": 0.65, "reason": "no_layer_scores"}
        arr = np.array(candidates, dtype=np.float32)
        disagreement = float(np.std(arr))
        distance = abs(float(score) - 0.50) * 2.0
        confidence = self._clip01(0.42 + 0.35 * distance + 0.23 * (1.0 - min(disagreement, 1.0)))
        uncertainty = self._clip01(1.0 - confidence)
        return {
            "confidence": round(float(confidence), 4),
            "uncertainty": round(float(uncertainty), 4),
            "layer_score_agreement_std": round(disagreement, 4),
            "scores_used": [round(float(x), 4) for x in candidates],
            "meaning": "Higher confidence means the evidence layers agree and the score is far from the decision boundary.",
        }

    @staticmethod
    def _clip01(value: float) -> float:
        return float(max(0.0, min(1.0, value)))

    # ------------------------------------------------------------------
    # Fusion helpers
    # ------------------------------------------------------------------
    def _weighted_average(self, parts: List[Tuple[str, float, float]]) -> Tuple[float, Dict[str, Any]]:
        valid = [(name, float(score), float(weight)) for name, score, weight in parts if weight > 0]
        total = sum(weight for _, _, weight in valid)
        if total <= 0:
            return 0.5, {}
        weights = [(name, score, weight / total) for name, score, weight in valid]
        fused = sum(score * norm_weight for _, score, norm_weight in weights)
        used = {name: {"score": round(score, 4), "weight": round(norm_weight, 4)} for name, score, norm_weight in weights}
        return fused, used

    def _notes(self, score: float, layers: Dict[str, Any], errors: List[str], local_scan: Optional[Dict[str, Any]] = None) -> List[str]:
        notes: List[str] = []
        if score >= 0.65:
            active = ["OpenCV"]
            if layers.get("mediapipe_face_mesh", {}).get("score") is not None:
                active.append("MediaPipe")
            if layers.get("transformer_video_model", {}).get("fake_probability") is not None:
                active.append("transformer")
            notes.append(f"High temporal suspicion after fusing active evidence layers: {', '.join(active)}.")
        elif score >= 0.40:
            notes.append("Moderate temporal suspicion; some temporal signals require review by other agents.")
        else:
            notes.append("Low temporal suspicion from Agent 3 full-stack analysis.")
        if layers.get("transformer_video_model", {}).get("fake_probability") is not None:
            notes.append("VideoMAE transformer video model contributed a learned deepfake probability.")
        if layers.get("mediapipe_face_mesh", {}).get("score") is not None:
            notes.append("MediaPipe Face Mesh contributed landmark-jitter and mouth-motion evidence.")
        if local_scan and local_scan.get("peak_score") is not None:
            notes.append("Upgrade v3 scanned overlapping local windows and face-ROI evidence so brief/face-local artifacts are not averaged away.")
        if errors:
            notes.append("Some requested full-stack components failed; see error field for details.")
        return notes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run DeepTrace Agent 3 FULL STACK temporal inspector.")
    parser.add_argument("--file", "-f", required=True, help="Path to video/image")
    parser.add_argument("--model-id", default=DEFAULT_DEEPFAKE_VIDEOMAE_MODEL, help="HF VideoMAE/TimeSformer model id")
    parser.add_argument("--model-type", default="videomae", choices=["videomae", "timesformer", "auto"])
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--deep-frames", type=int, default=16)
    parser.add_argument("--resize-width", type=int, default=480)
    parser.add_argument("--allow-fallback", action="store_true", help="Do not mark missing deep/mediapipe as error")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    cfg = FullStackTemporalConfig(
        max_frames=args.max_frames,
        resize_width=args.resize_width,
        num_deep_frames=args.deep_frames,
        deep_model_id=args.model_id,
        deep_model_type=args.model_type,
        require_deep_model=not args.allow_fallback,
        require_mediapipe=not args.allow_fallback,
    )
    result = FullStackTemporalConsistencyAgent(cfg).analyze(args.file)
    print(result_to_pretty_json(result))
    if args.save:
        out = Path("outputs")
        out.mkdir(exist_ok=True)
        p = out / f"{Path(args.file).stem}_temporal_fullstack_result.json"
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved to: {p}")
