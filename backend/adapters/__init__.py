"""Adapter registry — uniform run(...) entrypoint per agent."""
from . import (
    agent1_adapter,
    agent2_adapter,
    agent3_adapter,
    agent4_adapter,
    agent5_adapter,
)

ADAPTERS = {
    "agent_1": agent1_adapter.run,
    "agent_2": agent2_adapter.run,
    "agent_3": agent3_adapter.run,
    "agent_4": agent4_adapter.run,
    "agent_5": agent5_adapter.run,
}

__all__ = ["ADAPTERS"]
