from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FrameEvidence(BaseModel):
    frame_index: int
    timestamp: Optional[float] = None
    score: float = Field(ge=0.0, le=1.0)
    local_npr_score: float = Field(ge=0.0, le=1.0)
    fft_anomaly_score: float = Field(ge=0.0, le=1.0)
    dct_artifact_score: float = Field(ge=0.0, le=1.0)
    wavelet_irregularity: float = Field(ge=0.0, le=1.0)
    illumination_inconsistency: float = Field(ge=0.0, le=1.0)
    compression_level: float = Field(ge=0.0, le=1.0)
    blur_level: float = Field(ge=0.0, le=1.0)
    dominant_artifacts: List[str]


class Agent2Evidence(BaseModel):
    local_npr_score: float = Field(ge=0.0, le=1.0)
    fft_anomaly_score: float = Field(ge=0.0, le=1.0)
    dct_artifact_score: float = Field(ge=0.0, le=1.0)
    wavelet_irregularity: float = Field(ge=0.0, le=1.0)
    illumination_inconsistency: float = Field(ge=0.0, le=1.0)
    compression_level: float = Field(ge=0.0, le=1.0)
    blur_level: float = Field(ge=0.0, le=1.0)
    reliability: str
    weights_used: Dict[str, float]
    dominant_artifacts: List[str]
    frame_count_analyzed: int
    notes: List[str]


class Agent2Result(BaseModel):
    agent_name: str = "lighting_physics"
    version: str = "2.0.0"
    score: float = Field(ge=0.0, le=1.0)
    verdict: str
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    applicable: bool = True
    evidence: Agent2Evidence
    frame_results: List[FrameEvidence]
    artifacts: Dict[str, str]
    processing_time: float
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
