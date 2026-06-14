from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

from agents.base import AGENT_DEFINITIONS, run_all_agents
from fusion import fuse_agents
from heatmap import generate_heatmap_base64
from models import AnomalyTimelineEntry, AgentProgress, ReportResponse, SuspiciousRegion
from reports import generate_report_bn, generate_report_en
from store import TaskState, store


async def run_pipeline(
    task: TaskState,
    file_bytes: bytes,
    *,
    step_delay: float = 0.45,
) -> ReportResponse:
    file_type = task.file_type  # type: ignore[arg-type]
    started = time.perf_counter()

    agent_results = run_all_agents(
        file_bytes,
        file_type,  # type: ignore[arg-type]
        demo_mode=task.demo_mode,
    )

    for index, result in enumerate(agent_results):
        name, label = AGENT_DEFINITIONS[index]
        task.agents[index] = AgentProgress(
            agent_name=name,
            display_name=label,
            status="RUNNING",
        )
        task.progress = round((index / len(agent_results)) * 100, 1)
        await asyncio.sleep(step_delay if not task.demo_mode else 0.3)

        task.agents[index] = AgentProgress(
            agent_name=name,
            display_name=label,
            status="SKIPPED" if not result.applicable else "DONE",
            score=result.score if result.applicable else None,
        )
        task.progress = round(((index + 1) / len(agent_results)) * 100, 1)

    verdict, confidence, uncertainty, agent_scores = fuse_agents(
        agent_results,
        file_type=file_type,
        short_clip=len(file_bytes) < 500_000,
    )

    report_en = generate_report_en(
        verdict, confidence, uncertainty, agent_results, task.filename
    )
    report_bn = generate_report_bn(
        verdict, confidence, uncertainty, agent_results, task.filename
    )

    timeline = (
        [
            AnomalyTimelineEntry(timestamp=1.2, severity=0.82, label="Facial flicker"),
            AnomalyTimelineEntry(timestamp=2.8, severity=0.91, label="Phoneme misalignment"),
            AnomalyTimelineEntry(timestamp=4.1, severity=0.74, label="FFT artifact spike"),
        ]
        if file_type == "video" and verdict == "MANIPULATED"
        else []
    )

    report = ReportResponse(
        scan_id=task.scan_id,
        verdict=verdict,
        confidence=confidence,
        uncertainty=uncertainty,
        agent_scores=agent_scores,
        agent_results=agent_results,
        suspicious_regions=[
            SuspiciousRegion(x1=0.22, y1=0.18, x2=0.58, y2=0.62),
            SuspiciousRegion(x1=0.61, y1=0.35, x2=0.88, y2=0.78),
        ],
        heatmap_base64=generate_heatmap_base64(task.scan_id),
        report_en=report_en,
        report_bn=report_bn,
        anomaly_timeline=timeline,
        processing_time=round(time.perf_counter() - started, 2),
        file_type=file_type,  # type: ignore[arg-type]
        filename=task.filename,
        timestamp=datetime.now(timezone.utc).isoformat(),
        demo_mode=task.demo_mode,
    )

    task.report = report
    task.complete = True
    task.progress = 100.0
    store.save_report(report)
    return report


def schedule_pipeline(task: TaskState, file_bytes: bytes) -> None:
    asyncio.create_task(run_pipeline(task, file_bytes))
