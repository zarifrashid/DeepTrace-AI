from __future__ import annotations

from models import AgentResult, Verdict


def generate_report_en(
    verdict: Verdict,
    confidence: float,
    uncertainty: float,
    agents: list[AgentResult],
    filename: str,
) -> str:
    verdict_text = {
        "MANIPULATED": "likely manipulated or synthetically generated",
        "AUTHENTIC": "consistent with authentic capture",
        "UNCERTAIN": "inconclusive and requires independent verification",
    }[verdict]

    lines = [
        "## Executive Summary",
        f"DeepTrace AI analyzed `{filename}` and determined the media is **{verdict_text}** "
        f"with a calibrated confidence of **{confidence * 100:.1f}%** (±{uncertainty * 100:.1f}%).",
        "",
        "This report was generated from structured forensic evidence produced by five parallel agents. "
        "The LLM explanation layer did not make the classification decision — it only explains pre-computed evidence.",
        "",
        "## Agent-by-Agent Evidence",
    ]

    for agent in agents:
        status = "N/A" if not agent.applicable else f"{agent.score * 100:.1f}% suspicion"
        lines.append(f"### {agent.display_name} ({status})")
        lines.append(agent.evidence.summary)
        if agent.evidence.detected_anomalies:
            for item in agent.evidence.detected_anomalies:
                lines.append(f"- {item}")
        lines.append("")

    lines.extend(
        [
            "## Confidence Assessment",
            f"- Verdict: **{verdict}**",
            f"- Calibrated confidence: **{confidence:.3f}**",
            f"- Uncertainty range: **±{uncertainty:.3f}**",
            "",
            "Independent verification is recommended when confidence is below 0.75.",
            "",
            "## Conclusion",
            "DeepTrace produces a case file — not a score alone. "
            "Findings above are suitable for journalistic review, institutional fraud workflows, "
            "and legal discovery preparation.",
        ]
    )
    return "\n".join(lines)


def generate_report_bn(
    verdict: Verdict,
    confidence: float,
    uncertainty: float,
    agents: list[AgentResult],
    filename: str,
) -> str:
    verdict_bn = {
        "MANIPULATED": "সম্ভাব্য manipulated বা synthetically তৈরি",
        "AUTHENTIC": "authentic capture-এর সাথে সামঞ্জস্যপূর্ণ",
        "UNCERTAIN": "অনিশ্চিত — স্বাধীন যাচাই প্রয়োজন",
    }[verdict]

    lines = [
        "## Executive Summary (বাংলা)",
        f"DeepTrace AI `{filename}` ফাইলটি বিশ্লেষণ করেছে এবং মিডিয়াটি **{verdict_bn}** "
        f"বলে নির্ধারণ করেছে — আস্থার মাত্রা **{confidence * 100:.1f}%** (±{uncertainty * 100:.1f}%)।",
        "",
        "এই রিপোর্ট পাঁচটি parallel forensic agent-এর structured evidence থেকে তৈরি। "
        "LLM শুধুমাত্র প্রমাণ ব্যাখ্যা করেছে — verdict নিজে নির্ধারণ করেনি।",
        "",
        "## Agent-by-Agent Evidence (এজেন্ট প্রমাণ)",
    ]

    for agent in agents:
        status = "N/A" if not agent.applicable else f"{agent.score * 100:.1f}% suspicion"
        lines.append(f"### {agent.display_name} ({status})")
        lines.append(agent.evidence.summary)
        for item in agent.evidence.detected_anomalies:
            lines.append(f"- {item}")
        lines.append("")

    lines.extend(
        [
            "## Confidence Assessment (আস্থা মূল্যায়ন)",
            f"- Verdict: **{verdict}**",
            f"- Calibrated confidence: **{confidence:.3f}**",
            f"- Uncertainty: **±{uncertainty:.3f}**",
            "",
            "## Conclusion (উপসংহার)",
            "DeepTrace একটি forensic case file প্রদান করে — শুধু একটি score নয়। "
            "এই ফলাফল সাংবাদিক, আর্থিক প্রতিষ্ঠান এবং আইনি workflow-এ ব্যবহারযোগ্য।",
        ]
    )
    return "\n".join(lines)
