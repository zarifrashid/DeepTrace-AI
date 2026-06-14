from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


Verdict = Literal["MANIPULATED", "AUTHENTIC", "UNCERTAIN"]
AgentName = Literal["facial", "lighting", "temporal", "audio", "semantic"]
AgentStatus = Literal["PENDING", "RUNNING", "DONE", "SKIPPED"]
FileType = Literal["image", "video"]


class AgentEvidence(BaseModel):
    summary: str
    details: dict = Field(default_factory=dict)
    detected_anomalies: list[str] = Field(default_factory=list)


class AgentResult(BaseModel):
    agent_name: AgentName
    display_name: str
    score: float
    evidence: AgentEvidence
    applicable: bool = True


class AgentProgress(BaseModel):
    agent_name: AgentName
    display_name: str
    status: AgentStatus
    score: Optional[float] = None


class StatusResponse(BaseModel):
    task_id: str
    scan_id: str
    progress: float
    complete: bool
    agents: list[AgentProgress]


class AnalyzeResponse(BaseModel):
    scan_id: str
    task_id: str
    message: str


class SuspiciousRegion(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class AnomalyTimelineEntry(BaseModel):
    timestamp: float
    severity: float
    label: str


class ReportResponse(BaseModel):
    scan_id: str
    verdict: Verdict
    confidence: float
    uncertainty: float
    agent_scores: dict[str, float]
    agent_results: list[AgentResult]
    suspicious_regions: list[SuspiciousRegion]
    heatmap_base64: str
    report_en: str
    report_bn: str
    anomaly_timeline: list[AnomalyTimelineEntry]
    processing_time: float
    file_type: FileType
    filename: str
    timestamp: str
    demo_mode: bool


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    agents_ready: bool
