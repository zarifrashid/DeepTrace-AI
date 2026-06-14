from __future__ import annotations

import math
from typing import Literal

from models import AgentResult, Verdict

DEFAULT_WEIGHTS = {
    "facial": 0.25,
    "lighting": 0.20,
    "temporal": 0.20,
    "audio": 0.15,
    "semantic": 0.20,
}


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _platt_scale(raw: float) -> float:
    return _sigmoid(4.2 * (raw - 0.5))


def fuse_agents(
    agents: list[AgentResult],
    *,
    file_type: str = "video",
    short_clip: bool = False,
) -> tuple[Verdict, float, float, dict[str, float]]:
    weights = DEFAULT_WEIGHTS.copy()

    if short_clip:
        weights["temporal"] = 0.10

    applicable = [a for a in agents if a.applicable]
    inactive = [a for a in agents if not a.applicable]
    redistributed = sum(weights[a.agent_name] for a in inactive)
    active_names = [a.agent_name for a in applicable]

    if active_names:
        per_agent_bonus = redistributed / len(active_names)
        for name in active_names:
            weights[name] += per_agent_bonus

    total_weight = sum(weights[a.agent_name] for a in applicable) or 1.0
    raw_confidence = sum(a.score * weights[a.agent_name] for a in applicable) / total_weight

    scores = [a.score for a in applicable]
    uncertainty = (
        (sum((s - raw_confidence) ** 2 for s in scores) / len(scores)) ** 0.5 if scores else 0.0
    )

    confidence = round(_platt_scale(raw_confidence), 3)
    uncertainty = round(min(uncertainty, 0.25), 3)

    if confidence > 0.65:
        verdict: Verdict = "MANIPULATED"
    elif confidence < 0.35:
        verdict = "AUTHENTIC"
    else:
        verdict = "UNCERTAIN"

    agent_scores = {a.agent_name: a.score for a in agents}
    return verdict, confidence, uncertainty, agent_scores
