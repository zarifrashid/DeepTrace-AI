from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class FaceDetection:
    bbox: List[int]
    confidence: float
    source: str
    landmarks: Optional[List[List[float]]] = None
    landmark_source: Optional[str] = None
    # Optional modern identity signal. Filled when InsightFace/ArcFace is available.
    embedding: Optional[List[float]] = None
    embedding_source: Optional[str] = None


@dataclass
class FrameResult:
    frame_index: int
    timestamp: Optional[float]
    score: float
    learned_forgery_score: float
    identity_consistency_score: float
    inner_outer_face_consistency: float
    landmark_geometry_score: float
    face_boundary_score: float
    synthetic_style_score: float
    channel_edge_score: float
    chromatic_halo_score: float
    clean_background_score: float
    portrait_composition_score: float
    blur_level: float
    face_quality_score: float
    face_bbox: Optional[List[int]]
    dominant_artifacts: List[str]
    heuristic_forgery_score: Optional[float] = None
    model_detector_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
