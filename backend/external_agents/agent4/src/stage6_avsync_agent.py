import argparse
import json
import time
from pathlib import Path


AGENT_NAME = "audio_visual_sync_inspector"
AGENT_VERSION = "1.0.0-independent"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def score_to_label(score: float | None) -> str:
    if score is None:
        return "unknown"

    if score < 0.30:
        return "low_suspicion"

    if score < 0.60:
        return "moderate_suspicion"

    return "high_suspicion"


def recommended_action(score: float | None, confidence: float | None, verdict: str | None = None) -> str:
    if score is None:
        return "Unable to evaluate audio-visual sync."

    if verdict == "insufficient_evidence":
        return "Evidence is insufficient for a reliable audio-visual sync verdict. Review manually or rerun with a clearer recording."

    if confidence is not None and confidence < 0.45:
        return "Evidence is limited. Review manually or rerun with clearer video."

    if score < 0.30:
        return "No strong audio-visual sync mismatch detected."

    if score < 0.60:
        return "Moderate audio-visual mismatch detected. Human review recommended."

    return "Strong audio-visual mismatch detected. Treat as suspicious and review carefully."


def build_english_summary(verdict: str, evidence: dict) -> str:
    word_count = evidence.get("word_count_analyzed")
    mismatch_count = evidence.get("mismatch_word_count")
    offset = evidence.get("estimated_offset_seconds")
    correlation = evidence.get("timeline_correlation_score")

    if verdict == "insufficient_evidence":
        return (
            "There is not enough reliable evidence to determine whether the audio and mouth "
            "movement are synchronized. Word-level transcription evidence was unavailable or "
            "based on placeholder activity detection rather than real speech recognition, so "
            "no specific word or mismatch counts are reported. A manual review or a re-run "
            "with a clearer audio track is recommended."
        )

    if verdict == "low_suspicion":
        return (
            f"The audio and mouth movement appear mostly synchronized. "
            f"The agent analyzed {word_count} spoken words and found {mismatch_count} strong mismatches. "
            f"Estimated timing offset was {offset} seconds with timeline correlation {correlation}."
        )

    if verdict == "moderate_suspicion":
        return (
            f"The agent found moderate audio-visual sync inconsistency. "
            f"It analyzed {word_count} spoken words and found {mismatch_count} mismatched words. "
            f"Estimated timing offset was {offset} seconds with timeline correlation {correlation}."
        )

    if verdict == "high_suspicion":
        return (
            f"The agent found strong evidence of audio-visual sync mismatch. "
            f"It analyzed {word_count} spoken words and found {mismatch_count} mismatched words. "
            f"Estimated timing offset was {offset} seconds with timeline correlation {correlation}."
        )

    return "The audio-visual sync result could not be summarized."


def build_bangla_summary(verdict: str, evidence: dict) -> str:
    word_count = evidence.get("word_count_analyzed")
    mismatch_count = evidence.get("mismatch_word_count")
    offset = evidence.get("estimated_offset_seconds")
    correlation = evidence.get("timeline_correlation_score")

    if verdict == "insufficient_evidence":
        return (
            "অডিও এবং মুখের নড়াচড়া সিঙ্কে আছে কিনা তা নির্ধারণের জন্য পর্যাপ্ত নির্ভরযোগ্য প্রমাণ নেই। "
            "শব্দ-স্তরের ট্রান্সক্রিপশন প্রমাণ পাওয়া যায়নি বা তা প্রকৃত স্পিচ রিকগনিশনের পরিবর্তে "
            "অডিও-অ্যাক্টিভিটি অনুমানের উপর ভিত্তি করে তৈরি, তাই কোনো নির্দিষ্ট শব্দ বা অমিল সংখ্যা "
            "প্রতিবেদনে দেওয়া হয়নি। ম্যানুয়াল পর্যালোচনা বা স্পষ্ট অডিও সহ পুনরায় চালানোর পরামর্শ দেওয়া হচ্ছে।"
        )

    if verdict == "low_suspicion":
        return (
            f"অডিও এবং মুখের নড়াচড়া বেশিরভাগ ক্ষেত্রে মিলেছে। "
            f"এজেন্ট {word_count}টি কথার অংশ বিশ্লেষণ করেছে এবং {mismatch_count}টি বড় অমিল পেয়েছে। "
            f"আনুমানিক টাইমিং অফসেট {offset} সেকেন্ড এবং টাইমলাইন করেলেশন {correlation}।"
        )

    if verdict == "moderate_suspicion":
        return (
            f"অডিও-ভিজ্যুয়াল সিঙ্কে মাঝারি মাত্রার অমিল পাওয়া গেছে। "
            f"এজেন্ট {word_count}টি কথার অংশ বিশ্লেষণ করেছে এবং {mismatch_count}টি অমিল পেয়েছে। "
            f"আনুমানিক টাইমিং অফসেট {offset} সেকেন্ড এবং টাইমলাইন করেলেশন {correlation}।"
        )

    if verdict == "high_suspicion":
        return (
            f"অডিও-ভিজ্যুয়াল সিঙ্কে শক্তিশালী অমিল পাওয়া গেছে। "
            f"এজেন্ট {word_count}টি কথার অংশ বিশ্লেষণ করেছে এবং {mismatch_count}টি অমিল পেয়েছে। "
            f"আনুমানিক টাইমিং অফসেট {offset} সেকেন্ড এবং টাইমলাইন করেলেশন {correlation}।"
        )

    return "অডিও-ভিজ্যুয়াল সিঙ্ক ফলাফল সংক্ষেপ করা যায়নি।"


def run_stage6(scan_dir: Path) -> dict:
    started_at = time.time()

    av_sync_path = scan_dir / "av_sync_result.json"
    audio_path = scan_dir / "audio_analysis.json"
    mouth_path = scan_dir / "mouth_analysis.json"
    transcription_path = scan_dir / "transcription.json"
    output_path = scan_dir / "avsync_agent_result.json"

    result = {
        "agent_name": AGENT_NAME,
        "agent_version": AGENT_VERSION,
        "stage": "stage_6_final_agent_wrapper",
        "status": None,
        "created_at": now_iso(),
        "scan_dir": str(scan_dir.resolve()),
        "output_path": str(output_path.resolve()),
        "applicable": None,
        "reason": None,
        "score": None,
        "verdict": None,
        "confidence": None,
        "confidence_label": None,
        "evidence": None,
        "report": None,
        "fusion_ready": False,
        "processing_time_seconds": None,
        "error": None,
    }

    if not scan_dir.exists():
        result.update({
            "status": "failed",
            "applicable": False,
            "reason": "scan_dir_not_found",
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        return result

    required_files = [av_sync_path, audio_path, mouth_path, transcription_path]
    missing = [path.name for path in required_files if not path.exists()]

    if missing:
        result.update({
            "status": "not_ready",
            "applicable": False,
            "reason": "missing_required_outputs",
            "error": f"Missing files: {', '.join(missing)}",
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    try:
        av_sync = load_json(av_sync_path)
        audio = load_json(audio_path)
        mouth = load_json(mouth_path)
        transcription = load_json(transcription_path)

        if av_sync.get("status") != "success":
            result.update({
                "status": "not_applicable",
                "applicable": False,
                "reason": av_sync.get("reason", "av_sync_stage_not_successful"),
                "processing_time_seconds": round(time.time() - started_at, 3),
            })
            output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            return result

        stage5_evidence = av_sync.get("evidence", {})

        score = safe_float(av_sync.get("score"), 0.0)
        confidence = safe_float(av_sync.get("confidence"), 0.0)
        verdict = av_sync.get("verdict") or score_to_label(score)

        # When stage5 marked evidence_quality as "limited" (including the
        # placeholder-transcription case from _ensure_transcription_fallback),
        # do not allow a confident high/low_suspicion verdict. Cap to
        # "insufficient_evidence" so downstream consumers/report text reflect
        # the lack of reliable evidence instead of fabricated specificity.
        evidence_quality = stage5_evidence.get("evidence_quality")
        limited_evidence = evidence_quality == "limited"
        if limited_evidence and verdict in ("high_suspicion", "moderate_suspicion", "low_suspicion"):
            verdict = "insufficient_evidence"

        estimated_offset = safe_float(stage5_evidence.get("estimated_offset_seconds"), None)
        sync_error = abs(estimated_offset) if estimated_offset is not None else None

        evidence = {
            "sync_error_seconds": round(sync_error, 3) if sync_error is not None else None,
            "suspicion_probability_percent": round(score * 100, 2),
            "sync_probability_percent": round((1.0 - score) * 100, 2),
            "evidence_quality": evidence_quality,
            "verdict_capped_due_to_limited_evidence": limited_evidence and av_sync.get("verdict") != verdict,
            "estimated_offset_seconds": estimated_offset,
            "timeline_correlation_score": stage5_evidence.get("timeline_correlation_score"),
            "word_count_analyzed": stage5_evidence.get("word_count_analyzed"),
            "mouth_samples_analyzed": stage5_evidence.get("mouth_samples_analyzed"),
            "mismatch_word_count": stage5_evidence.get("mismatch_word_count"),
            "weak_match_word_count": stage5_evidence.get("weak_match_word_count"),
            "mismatch_ratio": stage5_evidence.get("mismatch_ratio"),
            "weak_match_ratio": stage5_evidence.get("weak_match_ratio"),
            "face_detection_rate": stage5_evidence.get("face_detection_rate"),
            "audio_active_ratio": stage5_evidence.get("audio_active_ratio"),
            "audio_splice_score": stage5_evidence.get("audio_splice_score"),
            "language_detected": stage5_evidence.get("language"),
            "language_probability": stage5_evidence.get("language_probability"),
            "language_uncertainty_penalty": stage5_evidence.get("language_uncertainty_penalty"),
            "mouth_average_open_score": mouth.get("summary", {}).get("average_mouth_open_score"),
            "mouth_max_open_score": mouth.get("summary", {}).get("max_mouth_open_score"),
            "audio_duration_seconds": audio.get("audio_duration_seconds"),
            "transcription_engine": transcription.get("engine"),
            "transcription_model": transcription.get("model_name"),
            "method": "word_timestamp_to_mouth_open_alignment",
            "limitations": [
                "This agent detects audio-visual sync mismatch only.",
                "A low suspicion result does not prove the whole video is authentic.",
                "Accuracy improves when frame extraction FPS is increased.",
                "Other DeepTrace agents should evaluate face geometry, lighting, temporal stability, and semantic context."
            ],
        }

        report = {
            "summary_en": build_english_summary(verdict, evidence),
            "summary_bn": build_bangla_summary(verdict, evidence),
            "recommended_action": recommended_action(score, confidence, verdict),
            "technical_note": (
                "The result is based on word-level speech timestamps, MediaPipe mouth-open scores, "
                "audio activity analysis, and coarse timeline offset estimation."
            ),
        }

        result.update({
            "status": "success",
            "applicable": True,
            "reason": None,
            "suspicion_probability_percent": round(score * 100, 2),
            "sync_probability_percent": round((1.0 - score) * 100, 2),
            "score": round(score, 6),
            "verdict": verdict,
            "confidence": round(confidence, 6),
            "confidence_label": av_sync.get("confidence_label"),
            "evidence": evidence,
            "report": report,
            "fusion_ready": True,
            "processing_time_seconds": round(time.time() - started_at, 3),
        })

        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    except Exception as exc:
        result.update({
            "status": "failed",
            "applicable": False,
            "reason": "stage6_agent_wrapper_error",
            "error": str(exc),
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def main():
    parser = argparse.ArgumentParser(description="DeepTrace AV Sync Agent — Stage 6 Final Agent Wrapper")
    parser.add_argument("--scan-dir", required=True, help="Path to scan folder inside outputs")

    args = parser.parse_args()

    result = run_stage6(scan_dir=Path(args.scan_dir))

    print("\n==============================")
    print("DeepTrace AV Sync — Stage 6")
    print("==============================")
    print("Agent:", result["agent_name"])
    print("Status:", result["status"])
    print("Applicable:", result["applicable"])
    print("Reason:", result["reason"])
    print("Fusion ready:", result["fusion_ready"])
    print("Scan dir:", result["scan_dir"])

    if result["status"] == "success":
        print("AI AV-Sync Suspicion Possibility:", str(result["suspicion_probability_percent"]) + "%")
        print("AI Sync/Normal Possibility:", str(result["sync_probability_percent"]) + "%")
        print("Score:", result["score"])
        print("Verdict:", result["verdict"])
        print("Confidence:", result["confidence"])
        print("Confidence label:", result["confidence_label"])
        print("Sync error seconds:", result["evidence"]["sync_error_seconds"])
        print("Words analyzed:", result["evidence"]["word_count_analyzed"])
        print("Mouth samples:", result["evidence"]["mouth_samples_analyzed"])
        print("Mismatch words:", result["evidence"]["mismatch_word_count"])
        print("Estimated offset:", result["evidence"]["estimated_offset_seconds"])
        print("Timeline correlation:", result["evidence"]["timeline_correlation_score"])
        print("Language:", result["evidence"]["language_detected"])

        print("\nEnglish Summary:")
        print(result["report"]["summary_en"])

        print("\nBangla Summary:")
        print(result["report"]["summary_bn"])

        print("\nRecommended Action:")
        print(result["report"]["recommended_action"])

    print("Output:", result["output_path"])
    print("Processing time:", result["processing_time_seconds"], "seconds")

    if result["error"]:
        print("Error:", result["error"])

    print("==============================\n")

    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()