from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from models import AgentProgress, ReportResponse, StatusResponse


@dataclass
class TaskState:
    task_id: str
    scan_id: str
    filename: str
    file_type: str
    demo_mode: bool
    progress: float = 0.0
    complete: bool = False
    agents: list[AgentProgress] = field(default_factory=list)
    report: Optional[ReportResponse] = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ScanStore:
    def __init__(self) -> None:
        self.tasks: dict[str, TaskState] = {}
        self.reports: dict[str, ReportResponse] = {}

    def create_task(
        self,
        filename: str,
        file_type: str,
        demo_mode: bool,
        agent_names: list[tuple[str, str]],
    ) -> TaskState:
        scan_id = str(uuid4())
        task_id = str(uuid4())
        agents = [
            AgentProgress(agent_name=name, display_name=label, status="PENDING")
            for name, label in agent_names
        ]
        state = TaskState(
            task_id=task_id,
            scan_id=scan_id,
            filename=filename,
            file_type=file_type,
            demo_mode=demo_mode,
            agents=agents,
        )
        self.tasks[task_id] = state
        return state

    def get_task(self, task_id: str) -> Optional[TaskState]:
        return self.tasks.get(task_id)

    def get_report(self, scan_id: str) -> Optional[ReportResponse]:
        return self.reports.get(scan_id)

    def save_report(self, report: ReportResponse) -> None:
        self.reports[report.scan_id] = report

    def status(self, task_id: str) -> Optional[StatusResponse]:
        task = self.get_task(task_id)
        if not task:
            return None
        return StatusResponse(
            task_id=task.task_id,
            scan_id=task.scan_id,
            progress=task.progress,
            complete=task.complete,
            agents=task.agents,
        )


store = ScanStore()
