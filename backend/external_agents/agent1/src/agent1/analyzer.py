from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .face import FaceAnalyzer
from .model_adapter import LearnedForgeryAdapter
from .features import (
    bbox_temporal_instability,
    dominant_artifacts_from_metrics,
    face_boundary_score,
    identity_descriptor,
    identity_drift_score,
    inner_outer_consistency_score,
    landmark_geometry_score,
    local_forgery_texture_score,
    quality_metrics,
    synthetic_portrait_style_score,
)
from .fusion import (
    aggregate_frame_scores,
    confidence_from_score,
    frame_score,
    reliability_label,
    uncertainty_from_metrics,
    verdict_from_score,
)
from .schemas import FaceDetection, FrameResult
from .utils import ensure_dir, extract_frames, safe_json_dump, safe_mean
from .visuals import save_boundary_heatmap, save_debug_overlay, save_face_crop, save_landmark_overlay


class FacialGeometryInspectorV2:
    def __init__(self, allow_center_fallback: bool = True):
        self.face_analyzer = FaceAnalyzer(allow_center_fallback=allow_center_fallback)
        self.learned_adapter = LearnedForgeryAdapter()
        self.version = "2.4.0"
        # #65: stat the model file once at construction time instead of once per
        # frame; also distinguishes "model file missing" from "onnxruntime import
        # failed" so the diagnostic note below isn't misleading in the latter case.
        self._learned_adapter_model_file_exists = self.learned_adapter.model_path.exists()

    def analyze(self, input_path: str | Path, output_dir: str | Path = "outputs/agent1_run", max_frames: int = 12) -> Dict[str, Any]:
        start = time.time()
        output_dir = ensure_dir(output_dir)

        try:
            frames, timestamps, file_type = extract_frames(input_path, max_frames=max_frames)
        except Exception as e:
            return self._error_result(str(e), start)

        frame_results: List[FrameResult] = []
        raw_subscore_sets: List[List[float]] = []
        geometry_detail_records: List[Dict[str, Any]] = []
        bboxes: List[List[int]] = []
        descriptors: List[np.ndarray] = []
        notes: List[str] = []
        dominant_all: List[str] = []
        detection_sources: List[str] = []
        embedding_sources: List[str] = []
        real_embedding_frames = 0
        backend_status = self.face_analyzer.backend_status()
        backend_status["onnx_learned_forgery_adapter"] = self.learned_adapter.available
        backend_status["onnx_learned_forgery_adapter_status"] = self.learned_adapter.status()
        if backend_status.get("insightface_arcface") and backend_status.get("mediapipe_face_mesh") and self.learned_adapter.available:
            execution_mode = "FULL_PLUS_LEARNED_MODEL"
        elif backend_status.get("insightface_arcface") and backend_status.get("mediapipe_face_mesh"):
            execution_mode = "FULL_HEURISTIC_MODE"
        elif backend_status.get("mediapipe_face_mesh") or backend_status.get("insightface_arcface"):
            execution_mode = "PARTIAL_MODE"
        else:
            execution_mode = "FALLBACK_MODE"
        fallback_landmarks_any = False
        best_artifact_frame: Optional[int] = None
        best_artifact_score = -1.0
        reference_frame = frames[0]
        reference_detection = None

        for idx, frame in enumerate(frames):
            det = self.face_analyzer.detect_primary_face(frame)
            if det is None:
                frame_results.append(
                    FrameResult(
                        frame_index=idx,
                        timestamp=timestamps[idx] if idx < len(timestamps) else None,
                        score=0.0,
                        learned_forgery_score=0.0,
                        identity_consistency_score=0.0,
                        inner_outer_face_consistency=0.0,
                        landmark_geometry_score=0.0,
                        face_boundary_score=0.0,
                        blur_level=1.0,
                        face_quality_score=0.0,
                        face_bbox=None,
                        dominant_artifacts=["no face detected"],
                    )
                )
                continue

            if reference_detection is None:
                reference_detection = det
                reference_frame = frame

            bboxes.append(det.bbox)
            detection_sources.append(det.source)
            if det.landmark_source == "bbox_approximation":
                fallback_landmarks_any = True

            q = quality_metrics(frame, det.bbox, det.confidence, det.landmark_source)
            heuristic_score = local_forgery_texture_score(frame, det.bbox)
            model_score, model_error = self.learned_adapter.predict(frame, det.bbox)
            # Use the real learned model when available, but keep heuristic evidence as a
            # supporting floor so visual artifacts are not discarded.
            if model_score is not None:
                learned_score = max(float(model_score), 0.70 * float(heuristic_score))
            else:
                learned_score = float(heuristic_score)
            boundary_score = face_boundary_score(frame, det.bbox)
            inner_outer_score = inner_outer_consistency_score(frame, det.bbox)
            geometry_score, geometry_details = landmark_geometry_score(det.landmarks, det.bbox, det.landmark_source)
            synthetic_score, synthetic_details = synthetic_portrait_style_score(frame, det.bbox)
            geometry_detail_records.append(geometry_details)
            quality_artifact = max(0.0, 1.0 - float(q["face_quality_score"])) * 0.30

            if det.embedding is not None:
                descriptor = np.asarray(det.embedding, dtype=np.float32)
                real_embedding_frames += 1
                if det.embedding_source:
                    embedding_sources.append(det.embedding_source)
            else:
                descriptor = identity_descriptor(frame, det.bbox)
                embedding_sources.append("color_texture_fallback")
            descriptors.append(descriptor)

            per_frame_metrics: Dict[str, float] = {
                "learned_forgery_score": learned_score,
                "heuristic_forgery_score": heuristic_score,
                "model_detector_score": model_score if model_score is not None else 0.0,
                "identity_consistency_score": inner_outer_score,
                "inner_outer_face_consistency": inner_outer_score,
                "face_boundary_score": boundary_score,
                "landmark_geometry_score": geometry_score,
                "synthetic_style_score": synthetic_score,
                "channel_edge_score": synthetic_details.get("channel_edge_score", 0.0),
                "chromatic_halo_score": synthetic_details.get("chromatic_halo_score", 0.0),
                "clean_background_score": synthetic_details.get("clean_background_score", 0.0),
                "portrait_composition_score": synthetic_details.get("portrait_composition_score", 0.0),
                "temporal_identity_drift_score": 0.0,
                "quality_artifact_score": quality_artifact,
                "face_quality_score": float(q["face_quality_score"]),
            }
            score = frame_score(per_frame_metrics, mode=file_type)
            artifacts = dominant_artifacts_from_metrics({
                **per_frame_metrics,
                "blur_level": float(q["blur_level"]),
            })

            if model_error and self._learned_adapter_model_file_exists:
                artifacts.append("learned ONNX detector failed; heuristic face-forgery score used")

            if det.source == "center_fallback_low_confidence":
                artifacts.append("low-confidence center face proposal; install MediaPipe/InsightFace for stronger detection")
                notes.append("Primary detector did not find a face; center fallback was used for this frame.")

            if det.landmark_source == "bbox_approximation":
                notes.append("MediaPipe FaceMesh was unavailable or failed; geometric evidence uses fallback landmarks.")

            raw_subscore_sets.append([learned_score, inner_outer_score, boundary_score, geometry_score, synthetic_score])
            if score > best_artifact_score:
                best_artifact_score = score
                best_artifact_frame = idx
                reference_frame = frame
                reference_detection = det

            dominant_all.extend(artifacts)
            frame_results.append(
                FrameResult(
                    frame_index=idx,
                    timestamp=timestamps[idx] if idx < len(timestamps) else None,
                    score=float(score),
                    learned_forgery_score=float(learned_score),
                    heuristic_forgery_score=float(heuristic_score),
                    model_detector_score=float(model_score) if model_score is not None else None,
                    identity_consistency_score=float(inner_outer_score),
                    inner_outer_face_consistency=float(inner_outer_score),
                    landmark_geometry_score=float(geometry_score),
                    face_boundary_score=float(boundary_score),
                    synthetic_style_score=float(synthetic_score),
                    channel_edge_score=float(synthetic_details.get("channel_edge_score", 0.0)),
                    chromatic_halo_score=float(synthetic_details.get("chromatic_halo_score", 0.0)),
                    clean_background_score=float(synthetic_details.get("clean_background_score", 0.0)),
                    portrait_composition_score=float(synthetic_details.get("portrait_composition_score", 0.0)),
                    blur_level=float(q["blur_level"]),
                    face_quality_score=float(q["face_quality_score"]),
                    face_bbox=det.bbox,
                    dominant_artifacts=artifacts,
                )
            )

        valid_frame_scores = [fr.score for fr in frame_results if fr.face_bbox is not None]
        if not valid_frame_scores:
            result = self._no_face_result(start, file_type, len(frames), frame_results)
            safe_json_dump(result, output_dir / "result.json")
            return result

        # #67: defensive fallback. reference_detection/reference_frame should always
        # be set whenever valid_frame_scores is non-empty (every frame that produced
        # a face_bbox also set reference_detection on its first iteration), but this
        # ties the invariant explicitly instead of relying on code-flow coincidence.
        if reference_detection is None:
            for fr in frame_results:
                if fr.face_bbox is not None:
                    reference_detection = FaceDetection(
                        bbox=fr.face_bbox,
                        confidence=0.5,
                        source="reference_fallback",
                    )
                    reference_frame = frames[fr.frame_index]
                    break

        temporal_identity_drift = identity_drift_score(descriptors)
        temporal_bbox_instability = bbox_temporal_instability(bboxes)
        temporal_score = max(temporal_identity_drift, temporal_bbox_instability)

        # Inject video temporal evidence into final aggregate if this is a video.
        if file_type == "video" and len(valid_frame_scores) >= 2:
            adjusted = []
            for fr in frame_results:
                if fr.face_bbox is None:
                    continue
                metrics = {
                    "learned_forgery_score": fr.learned_forgery_score,
                    "identity_consistency_score": fr.identity_consistency_score,
                    "face_boundary_score": fr.face_boundary_score,
                    "landmark_geometry_score": fr.landmark_geometry_score,
                    "synthetic_style_score": fr.synthetic_style_score,
                    "channel_edge_score": fr.channel_edge_score,
                    "chromatic_halo_score": fr.chromatic_halo_score,
                    "clean_background_score": fr.clean_background_score,
                    "portrait_composition_score": fr.portrait_composition_score,
                    "temporal_identity_drift_score": temporal_score,
                    "quality_artifact_score": max(0.0, 1.0 - fr.face_quality_score) * 0.30,
                    "face_quality_score": fr.face_quality_score,
                }
                adjusted.append(frame_score(metrics, mode="video"))
            final_score = aggregate_frame_scores(adjusted)
        else:
            final_score = aggregate_frame_scores(valid_frame_scores)

        subscore_flat: List[float] = []
        for s in raw_subscore_sets:
            subscore_flat.extend(s)
        if file_type == "video":
            subscore_flat.append(temporal_score)

        avg_quality = safe_mean([fr.face_quality_score for fr in frame_results if fr.face_bbox is not None], default=0.45)
        uncertainty = uncertainty_from_metrics(subscore_flat, avg_quality, len(valid_frame_scores), fallback_landmarks_any)
        reliability = reliability_label(uncertainty, avg_quality, fallback_landmarks_any)
        confidence = confidence_from_score(final_score, uncertainty, avg_quality)
        verdict = verdict_from_score(final_score, uncertainty, applicable=True)

        unique_artifacts = []
        for a in dominant_all:
            if a not in unique_artifacts:
                unique_artifacts.append(a)

        if file_type == "image":
            notes.append("Image mode: single-frame facial evidence only; no video identity drift available.")
        else:
            notes.append(f"Video mode: {len(valid_frame_scores)} face-containing frames analyzed.")
        notes.append("Agent 1 V2.4 uses InsightFace/ArcFace, MediaPipe geometry, synthetic portrait cues, and an optional ONNX learned face-forgery adapter.")
        if fallback_landmarks_any:
            notes.append("Install MediaPipe for stronger landmark geometry and more reliable overlays.")
        if real_embedding_frames == 0:
            notes.append("InsightFace/ArcFace embeddings were not available; identity drift used color-texture fallback descriptors.")
        else:
            notes.append(f"InsightFace/ArcFace identity embeddings used on {real_embedding_frames} frame(s).")

        artifacts: Dict[str, str] = {}
        if reference_detection is not None:
            artifacts["face_crop_path"] = save_face_crop(reference_frame, reference_detection.bbox, output_dir)
            artifacts["landmark_overlay_path"] = save_landmark_overlay(reference_frame, reference_detection.bbox, reference_detection.landmarks, output_dir)
            boundary = next((fr.face_boundary_score for fr in frame_results if fr.frame_index == best_artifact_frame), 0.0)
            artifacts["boundary_heatmap_path"] = save_boundary_heatmap(reference_frame, reference_detection.bbox, boundary, output_dir)
            artifacts["debug_overlay_path"] = save_debug_overlay(reference_frame, reference_detection.bbox, final_score, verdict, unique_artifacts, output_dir)

        result = {
            "agent_name": "facial_geometry",
            "version": self.version,
            "score": float(final_score),
            "verdict": verdict,
            "confidence": float(confidence),
            "uncertainty": float(uncertainty),
            "applicable": True,
            "evidence": {
                "face_count": int(len(valid_frame_scores)),
                "face_quality": reliability,
                "face_quality_score": float(avg_quality),
                "face_bbox": reference_detection.bbox if reference_detection is not None else None,
                "detection_sources": sorted(set(detection_sources)),
                "backend_status": backend_status,
                "execution_mode": execution_mode,
                "real_identity_embedding_available": bool(real_embedding_frames > 0),
                "identity_embedding_frames": int(real_embedding_frames),
                "identity_embedding_sources": sorted(set(embedding_sources)),
                "identity_descriptor_backend": "insightface_arcface" if real_embedding_frames > 0 else "color_texture_fallback",
                "learned_adapter_available": bool(self.learned_adapter.available),
                "learned_adapter_status": self.learned_adapter.status(),
                "learned_forgery_score": safe_mean([fr.learned_forgery_score for fr in frame_results if fr.face_bbox is not None]),
                "heuristic_forgery_score": safe_mean([fr.heuristic_forgery_score for fr in frame_results if fr.face_bbox is not None and fr.heuristic_forgery_score is not None]),
                "model_detector_score": safe_mean([fr.model_detector_score for fr in frame_results if fr.face_bbox is not None and fr.model_detector_score is not None]),
                "identity_consistency_score": safe_mean([fr.identity_consistency_score for fr in frame_results if fr.face_bbox is not None]),
                "identity_drift_score": float(temporal_identity_drift),
                "temporal_bbox_instability": float(temporal_bbox_instability),
                "inner_outer_face_consistency": safe_mean([fr.inner_outer_face_consistency for fr in frame_results if fr.face_bbox is not None]),
                "landmark_geometry_score": safe_mean([fr.landmark_geometry_score for fr in frame_results if fr.face_bbox is not None]),
                "eye_ratio_anomaly": bool(any(g.get("eye_ratio_anomaly", False) for g in geometry_detail_records)),
                "lip_alignment_anomaly": bool(any(g.get("lip_alignment_anomaly", False) for g in geometry_detail_records)),
                "jawline_asymmetry": safe_mean([float(g.get("jawline_asymmetry", 0.0)) for g in geometry_detail_records]),
                "landmark_source_weight": safe_mean([float(g.get("landmark_source_weight", 0.0)) for g in geometry_detail_records]),
                "face_boundary_score": safe_mean([fr.face_boundary_score for fr in frame_results if fr.face_bbox is not None]),
                "synthetic_style_score": safe_mean([fr.synthetic_style_score for fr in frame_results if fr.face_bbox is not None]),
                "channel_edge_score": safe_mean([fr.channel_edge_score for fr in frame_results if fr.face_bbox is not None]),
                "chromatic_halo_score": safe_mean([fr.chromatic_halo_score for fr in frame_results if fr.face_bbox is not None]),
                "clean_background_score": safe_mean([fr.clean_background_score for fr in frame_results if fr.face_bbox is not None]),
                "portrait_composition_score": safe_mean([fr.portrait_composition_score for fr in frame_results if fr.face_bbox is not None]),
                "occlusion_level": 0.0,
                "blur_level": safe_mean([fr.blur_level for fr in frame_results if fr.face_bbox is not None]),
                "pose_warning": bool(any(fr.face_quality_score < 0.30 for fr in frame_results if fr.face_bbox is not None)),
                "fallback_landmarks_used": bool(fallback_landmarks_any),
                "dominant_artifacts": unique_artifacts,
                "frame_count_analyzed": int(len(valid_frame_scores)),
                "notes": list(dict.fromkeys(notes)),
            },
            "frame_results": [fr.to_dict() for fr in frame_results],
            "artifacts": artifacts,
            "processing_time": float(time.time() - start),
            "error": None,
        }
        safe_json_dump(result, output_dir / "result.json")
        return result

    def _no_face_result(self, start: float, file_type: str, frame_count: int, frame_results: Optional[List[FrameResult]] = None) -> Dict[str, Any]:
        # #66: include the per-frame "no face detected" diagnostic entries that
        # were actually computed, instead of discarding them.
        return {
            "agent_name": "facial_geometry",
            "version": self.version,
            "score": 0.0,
            "verdict": "NOT_APPLICABLE",
            "confidence": 0.0,
            "uncertainty": 0.75,
            "applicable": False,
            "evidence": {
                "face_count": 0,
                "face_quality": "none",
                "dominant_artifacts": [],
                "frame_count_analyzed": int(frame_count),
                "notes": ["No analyzable face was detected; Agent 1 is not applicable for this media."],
            },
            "frame_results": [fr.to_dict() for fr in frame_results] if frame_results else [],
            "artifacts": {},
            "processing_time": float(time.time() - start),
            "error": None,
        }

    def _error_result(self, error: str, start: float) -> Dict[str, Any]:
        return {
            "agent_name": "facial_geometry",
            "version": self.version,
            "score": 0.5,
            "verdict": "UNCERTAIN",
            "confidence": 0.0,
            "uncertainty": 1.0,
            "applicable": True,
            "evidence": {
                "dominant_artifacts": [],
                "notes": ["Agent failed safely; use other DeepTrace agents for final fusion."],
            },
            "frame_results": [],
            "artifacts": {},
            "processing_time": float(time.time() - start),
            "error": error,
        }


# #68: FacialGeometryInspectorV2 (and its FaceAnalyzer/LearnedForgeryAdapter, which
# load InsightFace/MediaPipe/ONNX models) is expensive to construct. Re-creating it
# on every analyze_file() call adds significant per-request latency/memory under
# concurrent requests. Instead, lazily build a single module-level instance and
# reuse it across calls. A threading.Lock serializes both the lazy construction and
# the analyze() calls themselves, since the underlying detector backends
# (MediaPipe in particular) are not guaranteed safe for concurrent use from
# multiple threads, and the orchestrator runs agents concurrently in a thread pool.
_inspector_instance: Optional["FacialGeometryInspectorV2"] = None
_inspector_lock = threading.Lock()


def _get_inspector() -> "FacialGeometryInspectorV2":
    global _inspector_instance
    if _inspector_instance is None:
        with _inspector_lock:
            if _inspector_instance is None:
                _inspector_instance = FacialGeometryInspectorV2()
    return _inspector_instance


def analyze_file(input_path: str | Path, output_dir: str | Path = "outputs/agent1_run", max_frames: int = 12) -> Dict[str, Any]:
    inspector = _get_inspector()
    with _inspector_lock:
        return inspector.analyze(input_path, output_dir=output_dir, max_frames=max_frames)
