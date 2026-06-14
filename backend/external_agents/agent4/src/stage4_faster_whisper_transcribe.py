import argparse
import json
import time
from pathlib import Path

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def safe_round(value, digits=3):
    if value is None:
        return None
    return round(float(value), digits)


def run_stage4(
    scan_dir: Path,
    model_name: str = "tiny",
    device: str = "cpu",
    compute_type: str = "int8",
) -> dict:
    """
    Stage 4 fallback transcription engine.

    This uses faster-whisper instead of full WhisperX because full WhisperX can be
    blocked by Windows Application Control native DLL policies on some machines.
    The output contract stays compatible with the future AV-sync fusion stage:
    transcription.json still contains segments + word-level timestamps.
    """
    started_at = time.time()

    audio_path = scan_dir / "audio.wav"
    output_path = scan_dir / "transcription.json"

    result = {
        "stage": "stage_4_faster_whisper_transcription",
        "status": None,
        "created_at": now_iso(),
        "scan_dir": str(scan_dir.resolve()),
        "audio_path": str(audio_path.resolve()),
        "output_path": str(output_path.resolve()),
        "applicable": None,
        "reason": None,
        "engine": "faster-whisper",
        "model_name": model_name,
        "device": device,
        "compute_type": compute_type,
        "language": None,
        "language_probability": None,
        "duration_seconds": None,
        "segments": [],
        "words": [],
        "word_count": 0,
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

    if not audio_path.exists():
        result.update({
            "status": "not_applicable",
            "applicable": False,
            "reason": "audio_file_not_found",
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    if WhisperModel is None:
        result.update({
            "status": "failed",
            "applicable": False,
            "reason": "faster_whisper_not_installed",
            "error": "faster_whisper module is not installed",
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    try:
        print("Loading faster-whisper model. First run may take time...")

        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

        print("Transcribing with word timestamps...")

        segments_generator, info = model.transcribe(
            str(audio_path),
            beam_size=1,
            word_timestamps=True,
            vad_filter=False,
        )

        raw_segments = list(segments_generator)

        segments = []
        words = []

        for seg in raw_segments:
            segment_text = (seg.text or "").strip()

            if segment_text:
                segments.append({
                    "text": segment_text,
                    "start": safe_round(seg.start),
                    "end": safe_round(seg.end),
                })

            if seg.words:
                for w in seg.words:
                    word_text = (w.word or "").strip()

                    if not word_text:
                        continue

                    words.append({
                        "word": word_text,
                        "start": safe_round(w.start),
                        "end": safe_round(w.end),
                        "probability": safe_round(w.probability, 4),
                    })

        reason = "no_speech_detected" if len(segments) == 0 and len(words) == 0 else None

        result.update({
            "status": "success",
            "applicable": True,
            "reason": reason,
            "language": getattr(info, "language", None),
            "language_probability": safe_round(getattr(info, "language_probability", None), 4),
            "duration_seconds": safe_round(getattr(info, "duration", None)),
            "segments": segments,
            "words": words,
            "word_count": len(words),
            "processing_time_seconds": round(time.time() - started_at, 3),
        })

        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    except Exception as exc:
        result.update({
            "status": "failed",
            "applicable": False,
            "reason": "faster_whisper_transcription_error",
            "error": str(exc),
            "processing_time_seconds": round(time.time() - started_at, 3),
        })

        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def main():
    parser = argparse.ArgumentParser(description="DeepTrace AV Sync Agent — Stage 4 Faster-Whisper Transcription")
    parser.add_argument("--scan-dir", required=True)
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")

    args = parser.parse_args()

    result = run_stage4(
        scan_dir=Path(args.scan_dir),
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
    )

    print("\n==============================")
    print("DeepTrace AV Sync — Stage 4")
    print("==============================")
    print("Status:", result["status"])
    print("Applicable:", result["applicable"])
    print("Reason:", result["reason"])
    print("Engine:", result["engine"])
    print("Scan dir:", result["scan_dir"])
    print("Audio path:", result["audio_path"])
    print("Model:", result["model_name"])
    print("Device:", result["device"])
    print("Language:", result["language"])
    print("Language probability:", result["language_probability"])
    print("Duration:", result["duration_seconds"])
    print("Word count:", result["word_count"])
    print("Output:", result["output_path"])
    print("Processing time:", result["processing_time_seconds"], "seconds")

    if result["segments"]:
        print("\nSegments preview:")
        for seg in result["segments"][:3]:
            print(f'  [{seg["start"]} - {seg["end"]}] {seg["text"]}')

    if result["words"]:
        print("\nWords preview:")
        for word in result["words"][:10]:
            print(f'  {word["word"]} ({word["start"]} - {word["end"]})')

    if result["error"]:
        print("\nError:", result["error"])

    print("==============================\n")

    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
