"""Explanation layer.

The LLM NEVER classifies media and NEVER changes the verdict — it only narrates
the structured evidence the fusion engine already produced. If no LLM is
configured or the call fails, a deterministic rule-based report is returned so
the pipeline always yields report_en + report_bn.
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import report_templates
from .llm_reporter import generate_llm_forensic_report


def generate_forensic_report(fusion: Dict[str, Any], agents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build rule-based report, then optionally upgrade only the text via LLM.

    The fusion dict and agent outputs are treated as locked. This function
    returns report fields and metadata only; it never mutates scores, verdicts,
    thresholds, attention weights, or agent results.
    """
    rule_en = report_templates.build_report_en(fusion, agents)
    rule_bn = report_templates.build_report_bn(fusion, agents)
    rule_report = {
        "report_en": rule_en,
        "report_bn": rule_bn,
        "report_markdown": rule_en + "\n\n" + rule_bn,
        "report_source": "rule_based",
        "explanation_backend": "rule_based",
    }

    final_snapshot = dict(fusion)
    final_snapshot.update(rule_report)
    final_snapshot["agent_results"] = {r.get("agent_id", str(i)): r for i, r in enumerate(agents)}
    return generate_llm_forensic_report(final_snapshot, rule_report)
