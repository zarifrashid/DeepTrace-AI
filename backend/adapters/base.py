"""Shared adapter helpers: robust path resolution and import isolation."""
from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path
from typing import Iterator

# All agents live here, resolved relative to THIS file (move-safe, never CWD).
BACKEND_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_AGENTS = BACKEND_ROOT / "external_agents"

AGENT_DIRS = {
    "agent_1": EXTERNAL_AGENTS / "agent1",
    "agent_2": EXTERNAL_AGENTS / "agent2",
    "agent_3": EXTERNAL_AGENTS / "agent3",
    "agent_4": EXTERNAL_AGENTS / "agent4",
    "agent_5": EXTERNAL_AGENTS / "agent5",
}

# Per-agent timeouts (seconds) per integration spec.
TIMEOUTS = {
    "agent_1": 120, "agent_2": 120, "agent_3": 600, "agent_4": 300, "agent_5": 600,
}

# Guards mutation of the process-global sys.path (insert/import/remove) so
# concurrent agent threads (agents 1/2/3/5) and request-handler threads (e.g.
# routers/analyze.py's /api/agents/status) don't interleave and cause
# ModuleNotFoundError, wrong-module imports, or premature path removal.
SYS_PATH_LOCK = threading.Lock()

# Guards os.chdir(), which is process-wide. Separate from SYS_PATH_LOCK because
# the chdir critical sections (pushd) and sys.path critical sections
# (temp_syspath) can be nested/used independently; keeping them as distinct
# locks avoids forcing every sys.path operation to also serialize on chdir.
CHDIR_LOCK = threading.Lock()


@contextlib.contextmanager
def temp_syspath(*paths: Path) -> Iterator[None]:
    """Temporarily prepend paths to sys.path, then restore (also cleans cwd-sensitive imports)."""
    with SYS_PATH_LOCK:
        added = []
        for p in paths:
            sp = str(p)
            if sp not in sys.path:
                sys.path.insert(0, sp)
                added.append(sp)
        try:
            yield
        finally:
            for sp in added:
                with contextlib.suppress(ValueError):
                    sys.path.remove(sp)


@contextlib.contextmanager
def pushd(path: Path) -> Iterator[None]:
    """Temporarily chdir (some agents resolve resources relative to CWD)."""
    import os
    with CHDIR_LOCK:
        prev = os.getcwd()
        os.chdir(str(path))
        try:
            yield
        finally:
            os.chdir(prev)
