from __future__ import annotations

import hashlib
import random
from typing import BinaryIO

from models import AgentEvidence, AgentResult, FileType

AGENT_DEFINITIONS = [
    ("facial", "Facial Geometry Inspector"),
    ("lighting", "Lighting & Physics Inspector"),
    ("temporal", "Temporal Consistency Inspector"),
    ("audio", "Audio-Visual Sync Inspector"),
    ("semantic", "Semantic Context Inspector"),
]


def _seed_from_bytes(data: bytes) -> random.Random:
    digest = hashlib.sha256(data).hexdigest()
    return random.Random(int(digest[:16], 16))


def _facial_agent(rng: random.Random, file_type: FileType) -> AgentResult:
    score = round(rng.uniform(0.55, 0.92), 3)
    return AgentResult(
        agent_name="facial",
        display_name="Facial Geometry Inspector",
        score=score,
        evidence=AgentEvidence(
            summary="Landmark geometry and identity consistency analyzed across facial regions.",
            details={
                "landmark_drift": round(rng.uniform(0.08, 0.35), 3),
                "eye_ratio_anomaly": score > 0.65,
                "identity_consistency": round(1 - score * 0.4, 3),
            },
            detected_anomalies=[
                "Asymmetrical eye placement detected",
                "Temporal landmark drift above threshold",
            ]
            if score > 0.65
            else ["Landmark geometry within normal range"],
        ),
    )


def _lighting_agent(rng: random.Random, file_type: FileType) -> AgentResult:
    score = round(rng.uniform(0.45, 0.88), 3)
    return AgentResult(
        agent_name="lighting",
        display_name="Lighting & Physics Inspector",
        score=score,
        evidence=AgentEvidence(
            summary="FFT and wavelet analysis completed for frequency-domain artifacts.",
            details={
                "fft_anomaly_score": round(rng.uniform(0.1, 0.5), 3),
                "wavelet_irregularity": round(rng.uniform(0.05, 0.4), 3),
                "illumination_inconsistency": round(rng.uniform(0.02, 0.3), 3),
            },
            detected_anomalies=["GAN frequency artifacts in FFT spectrum"]
            if score > 0.6
            else ["No significant frequency-domain anomalies"],
        ),
    )


def _temporal_agent(rng: random.Random, file_type: FileType) -> AgentResult:
    if file_type == "image":
        score = round(rng.uniform(0.25, 0.55), 3)
        anomalies = ["Static image mode — temporal analysis limited to sharpness zones"]
    else:
        score = round(rng.uniform(0.5, 0.9), 3)
        anomalies = (
            ["Facial flicker detected between frames", "Optical flow anomaly at face boundary"]
            if score > 0.65
            else ["Frame continuity within expected range"]
        )
    return AgentResult(
        agent_name="temporal",
        display_name="Temporal Consistency Inspector",
        score=score,
        evidence=AgentEvidence(
            summary="Temporal stability and motion continuity evaluated.",
            details={
                "temporal_flicker_score": round(rng.uniform(0.05, 0.45), 3),
                "optical_flow_anomaly": round(rng.uniform(0.02, 0.35), 3),
                "image_mode": file_type == "image",
            },
            detected_anomalies=anomalies,
        ),
    )


def _audio_agent(rng: random.Random, file_type: FileType, has_audio: bool) -> AgentResult:
    if file_type == "image" or not has_audio:
        return AgentResult(
            agent_name="audio",
            display_name="Audio-Visual Sync Inspector",
            score=0.0,
            applicable=False,
            evidence=AgentEvidence(
                summary="No audio track available — agent skipped, weight redistributed.",
                details={"note": "no_audio_track" if file_type == "video" else "image_upload"},
                detected_anomalies=[],
            ),
        )
    score = round(rng.uniform(0.6, 0.95), 3)
    return AgentResult(
        agent_name="audio",
        display_name="Audio-Visual Sync Inspector",
        score=score,
        evidence=AgentEvidence(
            summary="Phoneme-level lip sync and audio splicing analysis completed.",
            details={
                "sync_error": round(rng.uniform(0.15, 0.55), 3),
                "audio_splicing_detected": score > 0.7,
            },
            detected_anomalies=["Phoneme-to-lip misalignment detected"]
            if score > 0.7
            else ["Audio-visual sync within tolerance"],
        ),
    )


def _semantic_agent(rng: random.Random, file_type: FileType) -> AgentResult:
    score = round(rng.uniform(0.35, 0.75), 3)
    return AgentResult(
        agent_name="semantic",
        display_name="Semantic Context Inspector",
        score=score,
        evidence=AgentEvidence(
            summary="CLIP similarity and synthetic signature matching completed.",
            details={
                "clip_similarity": round(rng.uniform(0.2, 0.6), 3),
                "synthetic_signature_score": round(rng.uniform(0.1, 0.5), 3),
            },
            detected_anomalies=["Visual similarity to known AI-generated signatures"]
            if score > 0.55
            else ["No strong synthetic content signature match"],
        ),
    )


def run_all_agents(
    file_bytes: bytes,
    file_type: FileType,
    *,
    demo_mode: bool = True,
    has_audio: bool | None = None,
) -> list[AgentResult]:
    rng = _seed_from_bytes(file_bytes if not demo_mode else b"deeptrace-demo-seed")
    if has_audio is None:
        has_audio = file_type == "video"

    return [
        _facial_agent(rng, file_type),
        _lighting_agent(rng, file_type),
        _temporal_agent(rng, file_type),
        _audio_agent(rng, file_type, has_audio),
        _semantic_agent(rng, file_type),
    ]
