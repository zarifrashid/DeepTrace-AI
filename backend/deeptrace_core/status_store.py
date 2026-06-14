"""Lightweight in-memory status store for the optional progress endpoint."""
from __future__ import annotations

import threading
import time
from typing import Any, Dict

from .schemas import ALL_AGENT_IDS

_LOCK = threading.Lock()
_STORE: Dict[str, Dict[str, Any]] = {}


def init_scan(scan_id: str) -> None:
    with _LOCK:
        _STORE[scan_id] = {
            "scan_id": scan_id,
            "overall_status": "running",
            "started_at": time.time(),
            "agents": {aid: {"status": "pending", "progress": 0} for aid in ALL_AGENT_IDS},
        }


def set_agent(scan_id: str, agent_id: str, status: str, progress: int) -> None:
    with _LOCK:
        s = _STORE.get(scan_id)
        if not s:
            return
        s["agents"][agent_id] = {"status": status, "progress": int(progress)}


def finish_scan(scan_id: str, overall: str = "completed") -> None:
    with _LOCK:
        s = _STORE.get(scan_id)
        if s:
            s["overall_status"] = overall
            s["finished_at"] = time.time()


def get_status(scan_id: str) -> Dict[str, Any] | None:
    with _LOCK:
        s = _STORE.get(scan_id)
        return dict(s) if s else None
