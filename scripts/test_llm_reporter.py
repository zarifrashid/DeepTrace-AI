"""Smoke tests for DeepTrace optional LLM forensic reporter.

Run from backend/:
    python ..\scripts\test_llm_reporter.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from deeptrace_core import llm_reporter  # noqa: E402


def _sample_result(verdict: str = "UNCERTAIN"):
    return {
        "verdict": verdict,
        "fusion_score": 0.472,
        "raw_score": 0.4165,
        "confidence": 0.4277,
        "uncertainty": 0.5723,
        "fusion_backend": "cross_attention_heuristic",
        "agent_agreement": "low",
        "recommendation": "Evidence is weak, missing, or conflicting. Treat the result as inconclusive and verify independently.",
        "attention_weights": {
            "facial_geometry": 0.1598,
            "lighting_physics": 0.2506,
            "temporal_stability": 0.456,
            "audio_visual_sync": 0.0527,
            "semantic_context": 0.081,
        },
        "cross_modal_interactions": [
            {"type": "strong_disagreement", "agents": ["agent_1", "agent_2", "agent_3"], "strength": 0.1117}
        ],
        "agent_results": {
            "agent_1": {
                "agent_id": "agent_1",
                "display_name": "Facial Geometry Inspector",
                "score": 0.6471,
                "verdict": "UNCERTAIN",
                "confidence": 0.5662,
                "uncertainty": 0.5485,
                "status": "completed",
                "applicable": True,
                "usable_for_fusion": True,
                "model_backend": "fallback",
                "evidence": {"learned_forgery_score": 0.6866, "synthetic_style_score": 0.4293, "chromatic_halo_score": 0.5813},
                "warnings": ["MediaPipe FaceMesh unavailable", "InsightFace unavailable"],
            },
            "agent_2": {
                "agent_id": "agent_2",
                "display_name": "Lighting Physics Inspector",
                "score": 0.4038,
                "verdict": "UNCERTAIN",
                "confidence": 0.6415,
                "uncertainty": 0.4779,
                "status": "completed",
                "applicable": True,
                "usable_for_fusion": True,
                "model_backend": "real",
                "evidence": {"local_npr_score": 0.4025, "wavelet_irregularity": 0.9309, "reliability": "medium"},
                "warnings": [],
            },
            "agent_3": {
                "agent_id": "agent_3",
                "display_name": "Temporal Stability Inspector",
                "score": 0.316,
                "verdict": "AUTHENTIC",
                "confidence": 0.7268,
                "uncertainty": 0.2732,
                "status": "completed",
                "applicable": True,
                "usable_for_fusion": True,
                "model_backend": "real",
                "evidence": {"optical_flow_anomaly": 0.1637, "flickering_score": 0.0019},
                "warnings": [],
            },
        },
        "timeline": [],
    }


def _rule_report():
    en = "# DeepTrace AI — Forensic Analysis Report\n\nFinal verdict: **Inconclusive (weak or conflicting evidence)**. Fusion score: 47.2% | Confidence: 42.8% | Uncertainty: 57.2%."
    bn = "# DeepTrace AI — ফরেনসিক বিশ্লেষণ প্রতিবেদন\n\nচূড়ান্ত রায়: **অনিশ্চিত (দুর্বল বা পরস্পরবিরোধী প্রমাণ)**। ফিউশন স্কোর: 47.2% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%。"
    return {"report_en": en, "report_bn": bn, "report_markdown": en + "\n\n" + bn, "report_source": "rule_based"}


def _clear_env():
    for key in ("DEEPTRACE_LLM_REPORTS", "DEEPTRACE_LLM_PROVIDER", "DEEPTRACE_LLM_MODEL", "OPENAI_API_KEY", "DEEPTRACE_OLLAMA_URL"):
        os.environ.pop(key, None)


def assert_true(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("PASS:", msg)


def test_disabled_fallback():
    _clear_env()
    out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "rule_based", "LLM disabled -> rule_based fallback")
    assert_true(out["llm_metadata"]["used"] is False, "LLM disabled metadata used=false")
    assert_true("disabled" in out["llm_metadata"]["fallback_reason"], "LLM disabled fallback reason recorded")


def test_missing_key_fallback():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "rule_based", "Missing API key -> rule_based fallback")
    assert_true("OPENAI_API_KEY missing" in out["llm_metadata"]["fallback_reason"], "Missing API key fallback reason recorded")


def test_mock_success():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["DEEPTRACE_LLM_PROVIDER"] = "openai"
    os.environ["DEEPTRACE_LLM_MODEL"] = "mock-model"
    os.environ["OPENAI_API_KEY"] = "test-key"
    mock_payload = json.dumps({
        "report_en": "# DeepTrace AI — Forensic Analysis Report\n\nFinal verdict: **Inconclusive (weak or conflicting evidence)**. Fusion score: 47.2% | Confidence: 42.8% | Uncertainty: 57.2%. This UNCERTAIN result reflects conflicting forensic evidence and requires independent verification.",
        "report_bn": "# DeepTrace AI — ফরেনসিক বিশ্লেষণ প্রতিবেদন\n\nচূড়ান্ত রায়: **অনিশ্চিত (দুর্বল বা পরস্পরবিরোধী প্রমাণ)**। ফিউশন স্কোর: 47.2% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%। এই অনিশ্চিত ফলাফল পরস্পরবিরোধী ফরেনসিক প্রমাণ নির্দেশ করে।",
    }, ensure_ascii=False)
    with patch.object(llm_reporter, "_call_openai", return_value=mock_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "llm", "Mock LLM success -> report_source llm")
    assert_true(out["explanation_backend"] == "llm", "Mock LLM success -> explanation_backend llm")
    assert_true(out["llm_metadata"]["validated"] is True, "Mock LLM success validated")
    assert_true("47.2%" in out["report_en"], "Mock LLM preserved fusion score")


def test_invalid_verdict_fallback():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["OPENAI_API_KEY"] = "test-key"
    bad_payload = json.dumps({
        "report_en": "# Report\n\nFinal verdict: Manipulated. Fusion score: 47.2% | Confidence: 42.8% | Uncertainty: 57.2%. This is definitely fake.",
        "report_bn": "# রিপোর্ট\n\nচূড়ান্ত রায়: কারসাজিকৃত। ফিউশন স্কোর: 47.2% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%।",
    }, ensure_ascii=False)
    with patch.object(llm_reporter, "_call_openai", return_value=bad_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result("UNCERTAIN"), _rule_report())
    assert_true(out["report_source"] == "rule_based", "Invalid LLM verdict -> fallback")
    assert_true("validation failed" in out["llm_metadata"]["fallback_reason"], "Invalid verdict validation reason recorded")


def test_wrong_score_fallback():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["OPENAI_API_KEY"] = "test-key"
    bad_payload = json.dumps({
        "report_en": "# Report\n\nFinal verdict: Inconclusive. Fusion score: 99.9% | Confidence: 42.8% | Uncertainty: 57.2%.",
        "report_bn": "# রিপোর্ট\n\nচূড়ান্ত রায়: অনিশ্চিত। ফিউশন স্কোর: 99.9% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%।",
    }, ensure_ascii=False)
    with patch.object(llm_reporter, "_call_openai", return_value=bad_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result("UNCERTAIN"), _rule_report())
    assert_true(out["report_source"] == "rule_based", "Wrong LLM score -> fallback")
    assert_true("missing_locked_numeric" in out["llm_metadata"]["fallback_reason"], "Wrong score validation reason recorded")


def test_ollama_connection_failure_fallback():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["DEEPTRACE_LLM_PROVIDER"] = "ollama"
    os.environ["DEEPTRACE_LLM_MODEL"] = "qwen2.5:3b"
    os.environ["DEEPTRACE_OLLAMA_URL"] = "http://127.0.0.1:9/api/chat"
    out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "rule_based", "Ollama unavailable -> rule_based fallback")
    assert_true(out["llm_metadata"]["provider"] == "ollama", "Ollama fallback metadata provider recorded")
    assert_true("Ollama" in out["llm_metadata"]["fallback_reason"], "Ollama failure reason recorded")


def test_mock_ollama_success():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["DEEPTRACE_LLM_PROVIDER"] = "ollama"
    os.environ["DEEPTRACE_LLM_MODEL"] = "qwen2.5:3b"
    mock_payload = json.dumps({
        "report_en": "# DeepTrace AI — Forensic Analysis Report\n\nFinal verdict: **Inconclusive (weak or conflicting evidence)**. Fusion score: 47.2% | Confidence: 42.8% | Uncertainty: 57.2%. This UNCERTAIN result reflects conflicting forensic evidence and requires independent verification.",
        "report_bn": "# DeepTrace AI — ফরেনসিক বিশ্লেষণ প্রতিবেদন\n\nচূড়ান্ত রায়: **অনিশ্চিত (দুর্বল বা পরস্পরবিরোধী প্রমাণ)**। ফিউশন স্কোর: 47.2% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%। এই অনিশ্চিত ফলাফল পরস্পরবিরোধী ফরেনসিক প্রমাণ নির্দেশ করে।",
    }, ensure_ascii=False)
    with patch.object(llm_reporter, "_call_ollama", return_value=mock_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "llm", "Mock Ollama success -> report_source llm")
    assert_true(out["llm_metadata"]["provider"] == "ollama", "Mock Ollama success provider recorded")
    assert_true(out["llm_metadata"]["validated"] is True, "Mock Ollama success validated")


def test_mock_ollama_invalid_verdict_fallback():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["DEEPTRACE_LLM_PROVIDER"] = "ollama"
    os.environ["DEEPTRACE_LLM_MODEL"] = "qwen2.5:3b"
    bad_payload = json.dumps({
        "report_en": "# Report\n\nFinal verdict: Manipulated. Fusion score: 47.2% | Confidence: 42.8% | Uncertainty: 57.2%. This is definitely fake.",
        "report_bn": "# রিপোর্ট\n\nচূড়ান্ত রায়: কারসাজিকৃত। ফিউশন স্কোর: 47.2% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%।",
    }, ensure_ascii=False)
    with patch.object(llm_reporter, "_call_ollama", return_value=bad_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result("UNCERTAIN"), _rule_report())
    assert_true(out["report_source"] == "rule_based", "Invalid Ollama verdict -> fallback")
    assert_true("validation failed" in out["llm_metadata"]["fallback_reason"], "Invalid Ollama verdict validation reason recorded")


def test_mock_ollama_marker_success():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["DEEPTRACE_LLM_PROVIDER"] = "ollama"
    os.environ["DEEPTRACE_LLM_MODEL"] = "qwen2.5:3b"
    mock_payload = """<<REPORT_EN>>
# DeepTrace AI — Forensic Analysis Report

Final verdict: **Inconclusive (weak or conflicting evidence)**. Fusion score: 47.2% | Confidence: 42.8% | Uncertainty: 57.2%. This UNCERTAIN result reflects conflicting forensic evidence and requires independent verification.
<<REPORT_BN>>
# DeepTrace AI — ফরেনসিক বিশ্লেষণ প্রতিবেদন

চূড়ান্ত রায়: **অনিশ্চিত (দুর্বল বা পরস্পরবিরোধী প্রমাণ)**। ফিউশন স্কোর: 47.2% | আস্থা: 42.8% | অনিশ্চয়তা: 57.2%। এই অনিশ্চিত ফলাফল পরস্পরবিরোধী ফরেনসিক প্রমাণ নির্দেশ করে।
<<END_REPORT>>"""
    with patch.object(llm_reporter, "_call_ollama", return_value=mock_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "llm", "Mock Ollama marker success -> report_source llm")
    assert_true(out["llm_metadata"]["provider"] == "ollama", "Mock Ollama marker success provider recorded")
    assert_true(out["llm_metadata"]["validated"] is True, "Mock Ollama marker success validated")


def test_mock_ollama_missing_locked_values_autofixed():
    _clear_env()
    os.environ["DEEPTRACE_LLM_REPORTS"] = "1"
    os.environ["DEEPTRACE_LLM_PROVIDER"] = "ollama"
    os.environ["DEEPTRACE_LLM_MODEL"] = "qwen2.5:3b"
    mock_payload = """<<REPORT_EN>>
# Report

The result is inconclusive because different forensic layers disagree. Manual review is recommended.
<<REPORT_BN>>
# রিপোর্ট

ফরেনসিক স্তরগুলোর মধ্যে মতভেদ থাকায় ফলাফল অনিশ্চিত। মানব যাচাই দরকার।
<<END_REPORT>>"""
    with patch.object(llm_reporter, "_call_ollama", return_value=mock_payload):
        out = llm_reporter.generate_llm_forensic_report(_sample_result(), _rule_report())
    assert_true(out["report_source"] == "llm", "Mock Ollama missing locked values -> deterministic locked summary autofix")
    assert_true("47.2%" in out["report_en"], "Ollama autofix inserted locked fusion score")
    assert_true(out["llm_metadata"]["classification_locked"] is True, "Ollama autofix keeps classification locked")


if __name__ == "__main__":
    test_disabled_fallback()
    test_missing_key_fallback()
    test_mock_success()
    test_invalid_verdict_fallback()
    test_wrong_score_fallback()
    test_ollama_connection_failure_fallback()
    test_mock_ollama_success()
    test_mock_ollama_marker_success()
    test_mock_ollama_invalid_verdict_fallback()
    test_mock_ollama_missing_locked_values_autofixed()
    print("\nAll LLM reporter tests passed.")
