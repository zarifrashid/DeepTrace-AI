from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .compression import estimate_compression
from .fusion import aggregate_frames, fuse_frame_scores, reliability_label, uncertainty_from_subscores, verdict_from_score
from .heatmap import save_evidence_images
from .lighting import analyze_lighting
from .local_artifacts import analyze_local_artifacts
from .preprocessing import load_media
from .schemas import Agent2Evidence, Agent2Result, FrameEvidence
from .spectral import analyze_dct, analyze_fft
from .utils import clamp01, ensure_dir, normalize_map, save_json
from .wavelet_features import analyze_wavelets


class Agent2LightingPhysics:
    """DeepTrace Agent 2 — Lighting & Physics Inspector V2.

    This class is intentionally dependency-light and works without heavy pretrained
    weights. It produces transparent forensic evidence and is ready to plug into
    the full DeepTrace fusion engine.
    """

    def __init__(self, max_frames: int = 12, max_side: int = 1024):
        self.max_frames = max_frames
        self.max_side = max_side
        self.version = "2.0.0"

    def analyze(self, input_path: str | Path, output_dir: str | Path | None = None) -> Agent2Result:
        started = time.time()
        output_dir = ensure_dir(output_dir or "outputs/agent2_result")
        try:
            media = load_media(input_path, max_frames=self.max_frames, max_side=self.max_side)
            frames = media["frames"]
            timestamps = media.get("timestamps") or [None] * len(frames)

            frame_results: List[FrameEvidence] = []
            frame_scores: List[float] = []
            all_subscores: List[float] = []
            accumulated_heatmap = None
            fft_spectrum_for_save = None
            reference_frame = frames[0]
            weights_used_last: Dict[str, float] = {}

            evidence_accumulator: Dict[str, List[float]] = {
                "local_npr_score": [],
                "fft_anomaly_score": [],
                "dct_artifact_score": [],
                "wavelet_irregularity": [],
                "illumination_inconsistency": [],
                "compression_level": [],
                "blur_level": [],
            }

            dominant_counter: Dict[str, int] = {}

            for idx, frame in enumerate(frames):
                frame_metrics, frame_heat, fft_vis, weights = self._analyze_frame(frame)
                score = frame_metrics["frame_score"]
                frame_scores.append(score)
                weights_used_last = weights

                sub_scores = [
                    frame_metrics["local_npr_score"],
                    frame_metrics["fft_anomaly_score"],
                    frame_metrics["dct_artifact_score"],
                    frame_metrics["wavelet_irregularity"],
                    frame_metrics["illumination_inconsistency"],
                ]
                all_subscores.extend(sub_scores)

                for key in evidence_accumulator:
                    evidence_accumulator[key].append(float(frame_metrics[key]))

                artifacts = self._dominant_artifacts(frame_metrics)
                for artifact in artifacts:
                    dominant_counter[artifact] = dominant_counter.get(artifact, 0) + 1

                frame_results.append(FrameEvidence(
                    frame_index=idx,
                    timestamp=timestamps[idx] if idx < len(timestamps) else None,
                    score=score,
                    local_npr_score=frame_metrics["local_npr_score"],
                    fft_anomaly_score=frame_metrics["fft_anomaly_score"],
                    dct_artifact_score=frame_metrics["dct_artifact_score"],
                    wavelet_irregularity=frame_metrics["wavelet_irregularity"],
                    illumination_inconsistency=frame_metrics["illumination_inconsistency"],
                    compression_level=frame_metrics["compression_level"],
                    blur_level=frame_metrics["blur_level"],
                    dominant_artifacts=artifacts,
                ))

                if accumulated_heatmap is None:
                    accumulated_heatmap = frame_heat
                else:
                    accumulated_heatmap = np.maximum(accumulated_heatmap, cv2.resize(frame_heat, (accumulated_heatmap.shape[1], accumulated_heatmap.shape[0])))
                if fft_spectrum_for_save is None:
                    fft_spectrum_for_save = fft_vis

            score = aggregate_frames(frame_scores)
            compression_level = float(np.mean(evidence_accumulator["compression_level"])) if evidence_accumulator["compression_level"] else 0.0
            blur_level = float(np.mean(evidence_accumulator["blur_level"])) if evidence_accumulator["blur_level"] else 0.0
            uncertainty = uncertainty_from_subscores(all_subscores, compression_level, blur_level, len(frames))
            confidence = clamp01(1.0 - uncertainty * 0.75)
            reliability = reliability_label(uncertainty, compression_level, blur_level)
            verdict = verdict_from_score(score, uncertainty)

            notes: List[str] = []
            if compression_level > 0.55:
                notes.append("High compression detected; global FFT/wavelet cues were down-weighted.")
            if blur_level > 0.65:
                notes.append("High blur detected; fine-grained pixel artifacts may be less reliable.")
            if media["file_type"] == "video":
                notes.append(f"Video mode: sampled {len(frames)} frames for Agent 2 analysis.")
            else:
                notes.append("Image mode: single-frame spectral and lighting analysis.")
            notes.append("Agent 2 is one forensic dimension and should be fused with other DeepTrace agents.")

            dominant_artifacts = [k for k, _ in sorted(dominant_counter.items(), key=lambda kv: kv[1], reverse=True)[:5]]
            if not dominant_artifacts:
                dominant_artifacts = ["no dominant lighting/physics artifact exceeded threshold"]

            evidence = Agent2Evidence(
                local_npr_score=clamp01(np.mean(evidence_accumulator["local_npr_score"]) if evidence_accumulator["local_npr_score"] else 0.0),
                fft_anomaly_score=clamp01(np.mean(evidence_accumulator["fft_anomaly_score"]) if evidence_accumulator["fft_anomaly_score"] else 0.0),
                dct_artifact_score=clamp01(np.mean(evidence_accumulator["dct_artifact_score"]) if evidence_accumulator["dct_artifact_score"] else 0.0),
                wavelet_irregularity=clamp01(np.mean(evidence_accumulator["wavelet_irregularity"]) if evidence_accumulator["wavelet_irregularity"] else 0.0),
                illumination_inconsistency=clamp01(np.mean(evidence_accumulator["illumination_inconsistency"]) if evidence_accumulator["illumination_inconsistency"] else 0.0),
                compression_level=clamp01(compression_level),
                blur_level=clamp01(blur_level),
                reliability=reliability,
                weights_used=weights_used_last,
                dominant_artifacts=dominant_artifacts,
                frame_count_analyzed=len(frames),
                notes=notes,
            )

            heat = normalize_map(accumulated_heatmap) if accumulated_heatmap is not None else np.zeros(reference_frame.shape[:2], dtype=np.float32)
            fft_vis = fft_spectrum_for_save if fft_spectrum_for_save is not None else np.zeros(reference_frame.shape[:2], dtype=np.float32)
            artifacts = save_evidence_images(reference_frame, heat, fft_vis, output_dir)

            result = Agent2Result(
                score=score,
                verdict=verdict,
                confidence=confidence,
                uncertainty=uncertainty,
                applicable=True,
                evidence=evidence,
                frame_results=frame_results,
                artifacts=artifacts,
                processing_time=time.time() - started,
                error=None,
            )
            save_json(result.to_dict(), Path(output_dir) / "result.json")
            return result
        except Exception as exc:
            # Clean up any partial artifact images written before the failure so
            # they aren't left dangling on disk (the result below reports
            # artifacts={}, so nothing should reference these stale files).
            for partial_name in (
                "agent2_heatmap.png",
                "agent2_overlay.png",
                "agent2_reference_frame.png",
                "fft_spectrum.png",
            ):
                partial_path = Path(output_dir) / partial_name
                try:
                    partial_path.unlink(missing_ok=True)
                except OSError:
                    pass

            fallback_evidence = Agent2Evidence(
                local_npr_score=0.0,
                fft_anomaly_score=0.0,
                dct_artifact_score=0.0,
                wavelet_irregularity=0.0,
                illumination_inconsistency=0.0,
                compression_level=0.0,
                blur_level=0.0,
                reliability="low",
                weights_used={},
                dominant_artifacts=[],
                frame_count_analyzed=0,
                notes=["Agent 2 failed gracefully; use UNCERTAIN at fusion layer."],
            )
            result = Agent2Result(
                score=0.5,
                verdict="UNCERTAIN",
                confidence=0.0,
                uncertainty=0.8,
                applicable=True,
                evidence=fallback_evidence,
                frame_results=[],
                artifacts={},
                processing_time=time.time() - started,
                error=f"agent_failure: {exc}",
            )
            save_json(result.to_dict(), Path(output_dir) / "result.json")
            return result

    def _analyze_frame(self, frame_bgr: np.ndarray):
        comp = estimate_compression(frame_bgr)
        local_metrics, local_heat = analyze_local_artifacts(frame_bgr)
        fft_metrics, fft_vis = analyze_fft(frame_bgr)
        dct_metrics, dct_heat = analyze_dct(frame_bgr)
        wavelet_metrics, wavelet_heat = analyze_wavelets(frame_bgr)
        lighting_metrics, lighting_heat, _bbox = analyze_lighting(frame_bgr)

        metrics = {
            **comp,
            **local_metrics,
            **fft_metrics,
            **dct_metrics,
            **wavelet_metrics,
            **lighting_metrics,
        }
        frame_score, weights = fuse_frame_scores(metrics)
        metrics["frame_score"] = frame_score

        # Combine maps. Local artifacts and wavelet/DCT get strongest visual evidence.
        combined_heat = normalize_map(
            0.42 * local_heat +
            0.20 * cv2.resize(dct_heat, (local_heat.shape[1], local_heat.shape[0])) +
            0.20 * cv2.resize(wavelet_heat, (local_heat.shape[1], local_heat.shape[0])) +
            0.18 * cv2.resize(lighting_heat, (local_heat.shape[1], local_heat.shape[0]))
        )
        return metrics, combined_heat, fft_vis, weights

    @staticmethod
    def _dominant_artifacts(metrics: Dict[str, float]) -> List[str]:
        labels = []
        if metrics.get("local_npr_score", 0) >= 0.62:
            labels.append("neighboring-pixel residual anomalies")
        if metrics.get("wavelet_irregularity", 0) >= 0.62:
            labels.append("multi-scale wavelet texture irregularity")
        if metrics.get("dct_artifact_score", 0) >= 0.62:
            labels.append("DCT high-frequency/block artifact structure")
        if metrics.get("fft_anomaly_score", 0) >= 0.62:
            labels.append("frequency-spectrum anomaly")
        if metrics.get("illumination_inconsistency", 0) >= 0.55:
            labels.append("face-scene illumination inconsistency")
        if metrics.get("compression_level", 0) >= 0.65:
            labels.append("heavy social-media-style compression; frequency evidence reduced")
        return labels
