"""Deterministic forensic report builders (English + Bangla). LLM-free fallback."""
from __future__ import annotations

import html
from typing import Any, Dict, List

from .schemas import AGENT_REGISTRY

DISCLAIMER_EN = ("DeepTrace AI provides probabilistic forensic evidence and should support, "
                 "not replace, independent human verification for legal, journalistic, or "
                 "institutional decisions.")
DISCLAIMER_BN = ("DeepTrace AI সম্ভাব্যতা-ভিত্তিক ফরেনসিক প্রমাণ প্রদান করে এবং আইনি, সাংবাদিকতা বা "
                 "প্রাতিষ্ঠানিক সিদ্ধান্তের জন্য স্বাধীন মানবিক যাচাইয়ের বিকল্প নয় — এটি কেবল সহায়ক।")

_VERDICT_EN = {"AUTHENTIC": "Authentic (no strong manipulation indicators)",
               "MANIPULATED": "Manipulated (strong forensic indicators present)",
               "UNCERTAIN": "Inconclusive (weak or conflicting evidence)",
               "NOT_APPLICABLE": "Not applicable"}
_VERDICT_BN = {"AUTHENTIC": "প্রামাণিক (শক্তিশালী কারসাজির ইঙ্গিত নেই)",
               "MANIPULATED": "কারসাজিকৃত (শক্তিশালী ফরেনসিক ইঙ্গিত রয়েছে)",
               "UNCERTAIN": "অনিশ্চিত (দুর্বল বা পরস্পরবিরোধী প্রমাণ)",
               "NOT_APPLICABLE": "প্রযোজ্য নয়"}


def _pct(x: Any) -> str:
    try:
        return f"{float(x) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _agent_line(r: Dict[str, Any], lang: str) -> str:
    meta = AGENT_REGISTRY[r["agent_id"]]
    name = meta["display_name"]
    member = meta["member"]
    status = r.get("status")
    verdict = r.get("verdict")
    if status in ("not_applicable", "skipped"):
        # skip_reason is set by adapters/agents and could in principle contain
        # free-form text; escape before embedding in report_en/report_bn.
        reason = html.escape(str(r.get("skip_reason") or "not applicable"))
        if lang == "bn":
            return f"- {name} ({member}): প্রযোজ্য নয় — {reason}।"
        return f"- {name} ({member}): not applicable — {reason}."
    if status == "failed":
        error = html.escape(str(r.get("error", "error")))
        if lang == "bn":
            return f"- {name} ({member}): বিশ্লেষণ ব্যর্থ; ফিউশন থেকে বাদ। ({error})"
        return f"- {name} ({member}): analysis failed; excluded from fusion. ({error})"
    backend = r.get("model_backend")
    if lang == "bn":
        return (f"- {name} ({member}): রায় {_VERDICT_BN.get(verdict, verdict)}, "
                f"সন্দেহ স্কোর {_pct(r.get('score'))}, আস্থা {_pct(r.get('confidence'))}, "
                f"অনিশ্চয়তা {_pct(r.get('uncertainty'))} [{backend}]।")
    return (f"- {name} ({member}): verdict {_VERDICT_EN.get(verdict, verdict)}, "
            f"suspicion {_pct(r.get('score'))}, confidence {_pct(r.get('confidence'))}, "
            f"uncertainty {_pct(r.get('uncertainty'))} [{backend}].")


def build_report_en(fusion: Dict[str, Any], agents: List[Dict[str, Any]]) -> str:
    v = fusion.get("verdict", "UNCERTAIN")
    lines = ["# DeepTrace AI — Forensic Analysis Report", ""]
    lines += ["## SECTION 1 — Executive Summary",
              f"Final verdict: **{_VERDICT_EN.get(v, v)}**.",
              f"Fusion score: {_pct(fusion.get('fusion_score'))} | "
              f"Confidence: {_pct(fusion.get('confidence'))} | "
              f"Uncertainty: {_pct(fusion.get('uncertainty'))}.",
              f"Usable forensic layers: {fusion.get('usable_agent_count', 0)} | "
              f"Agreement: {fusion.get('agent_agreement', 'low')}.",
              "DeepTrace analyzed this upload through facial geometry, lighting physics, "
              "temporal stability, audio-visual sync, and semantic context layers.", ""]
    if fusion.get("primary_signals"):
        lines.append("Primary signals: " + "; ".join(fusion["primary_signals"]) + ".")
    if fusion.get("missing_modalities"):
        lines.append("Layers not applicable to this media: " + ", ".join(fusion["missing_modalities"]) + ".")
    lines.append("")
    lines += ["## SECTION 2 — Agent-by-Agent Evidence"]
    lines += [_agent_line(r, "en") for r in agents]
    lines.append("")
    lines += ["## SECTION 3 — Confidence and Uncertainty Assessment",
              f"Overall confidence is {_pct(fusion.get('confidence'))} with uncertainty "
              f"{_pct(fusion.get('uncertainty'))}. "]
    if float(fusion.get("confidence", 0)) < 0.5 or v == "UNCERTAIN":
        lines.append("Confidence is limited; independent verification is strongly recommended.")
    if fusion.get("high_risk_agents"):
        lines.append("High-risk layers: " + ", ".join(fusion["high_risk_agents"]) + ".")
    lines.append("")
    lines += ["## SECTION 4 — Recommended Action / Conclusion",
              fusion.get("recommendation", ""), "", "---", DISCLAIMER_EN]
    return "\n".join(lines)


def build_report_bn(fusion: Dict[str, Any], agents: List[Dict[str, Any]]) -> str:
    v = fusion.get("verdict", "UNCERTAIN")
    lines = ["# DeepTrace AI — ফরেনসিক বিশ্লেষণ প্রতিবেদন", ""]
    lines += ["## বিভাগ ১ — নির্বাহী সারসংক্ষেপ",
              f"চূড়ান্ত রায়: **{_VERDICT_BN.get(v, v)}**।",
              f"ফিউশন স্কোর: {_pct(fusion.get('fusion_score'))} | "
              f"আস্থা: {_pct(fusion.get('confidence'))} | "
              f"অনিশ্চয়তা: {_pct(fusion.get('uncertainty'))}।",
              f"ব্যবহারযোগ্য ফরেনসিক স্তর: {fusion.get('usable_agent_count', 0)} | "
              f"একমত্য: {fusion.get('agent_agreement', 'low')}।",
              "DeepTrace এই আপলোডটি মুখের জ্যামিতি, আলোক-পদার্থবিদ্যা, সময়গত স্থিতিশীলতা, "
              "অডিও-ভিজ্যুয়াল সিঙ্ক এবং অর্থগত প্রসঙ্গ স্তরের মাধ্যমে বিশ্লেষণ করেছে।", ""]
    if fusion.get("missing_modalities"):
        lines.append("এই মিডিয়ার জন্য প্রযোজ্য নয় এমন স্তর: " + ", ".join(fusion["missing_modalities"]) + "।")
    lines.append("")
    lines += ["## বিভাগ ২ — স্তর-ভিত্তিক প্রমাণ"]
    lines += [_agent_line(r, "bn") for r in agents]
    lines.append("")
    lines += ["## বিভাগ ৩ — আস্থা ও অনিশ্চয়তা মূল্যায়ন",
              f"সামগ্রিক আস্থা {_pct(fusion.get('confidence'))}, অনিশ্চয়তা {_pct(fusion.get('uncertainty'))}।"]
    if float(fusion.get("confidence", 0)) < 0.5 or v == "UNCERTAIN":
        lines.append("আস্থা সীমিত; স্বাধীন যাচাই দৃঢ়ভাবে সুপারিশ করা হচ্ছে।")
    lines.append("")
    lines += ["## বিভাগ ৪ — প্রস্তাবিত পদক্ষেপ / উপসংহার",
              fusion.get("recommendation", ""), "", "---", DISCLAIMER_BN]
    return "\n".join(lines)
