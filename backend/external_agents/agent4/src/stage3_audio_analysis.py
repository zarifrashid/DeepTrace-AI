import argparse
import json
import math
import time
import wave
from pathlib import Path

import numpy as np


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def read_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    """
    Reads a PCM WAV file and returns normalized mono float32 samples in [-1, 1]
    plus the sample rate.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_count = wf.getnframes()
        raw = wf.readframes(frame_count)

    if sample_width != 2:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width}. Expected 16-bit PCM.")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    samples = samples / 32768.0
    return samples.astype(np.float32), sample_rate


def rms_dbfs(rms: float) -> float:
    if rms <= 1e-12:
        return -120.0
    return 20.0 * math.log10(rms)


def frame_rms(samples: np.ndarray, sample_rate: int, frame_ms: float = 50.0) -> list[dict]:
    frame_size = max(1, int(sample_rate * (frame_ms / 1000.0)))
    frames = []

    for start_idx in range(0, len(samples), frame_size):
        end_idx = min(len(samples), start_idx + frame_size)
        frame = samples[start_idx:end_idx]
        if len(frame) == 0:
            continue

        rms = float(np.sqrt(np.mean(frame ** 2)))
        frames.append({
            "start": round(start_idx / sample_rate, 3),
            "end": round(end_idx / sample_rate, 3),
            "rms": rms,
            "dbfs": round(rms_dbfs(rms), 3),
        })

    return frames


def merge_boolean_regions(frames: list[dict], active_flags: list[bool]) -> list[dict]:
    regions = []
    current_start = None
    current_end = None

    for frame, is_active in zip(frames, active_flags):
        if is_active:
            if current_start is None:
                current_start = frame["start"]
            current_end = frame["end"]
        else:
            if current_start is not None:
                regions.append({
                    "start": round(float(current_start), 3),
                    "end": round(float(current_end), 3),
                    "duration": round(float(current_end - current_start), 3),
                })
                current_start = None
                current_end = None

    if current_start is not None:
        regions.append({
            "start": round(float(current_start), 3),
            "end": round(float(current_end), 3),
            "duration": round(float(current_end - current_start), 3),
        })

    return regions


def assess_audio_quality_from_samples(samples: np.ndarray, sample_rate: int) -> dict:
    """
    Estimates whether the audio is suitable for speech/transcription analysis.
    This does not block the pipeline; it provides quality flags that Stage 5 can
    use to lower confidence/word-evidence weight when audio quality is poor.
    """
    if samples.size == 0:
        return {
            "quality_score": 0.0,
            "quality_label": "unusable",
            "rms_normalized": 0.0,
            "rms_int16_equivalent": 0.0,
            "peak_normalized": 0.0,
            "snr_estimate": 0.0,
            "clipping_ratio": 0.0,
            "flags": ["empty_audio"],
            "suitable_for_transcription": False,
            "note": "Audio contained no samples.",
        }

    abs_samples = np.abs(samples)
    rms_norm = float(np.sqrt(np.mean(samples ** 2)))
    peak_norm = float(np.max(abs_samples)) if abs_samples.size else 0.0
    rms_int16 = rms_norm * 32768.0

    # Lightweight rough SNR proxy. This is not a studio-grade SNR measurement,
    # but it is useful for flagging extremely weak or flat audio.
    noise_floor = float(np.percentile(abs_samples, 20)) if abs_samples.size else 0.0
    snr_estimate = float(rms_norm / (noise_floor + 1e-6))
    clipping_ratio = float(np.mean(abs_samples > 0.98)) if abs_samples.size else 0.0

    flags = []
    if rms_int16 < 500:
        flags.append("very_quiet_audio")
    if rms_norm < 0.01:
        flags.append("near_silent")
    if peak_norm < 0.03:
        flags.append("low_peak_level")
    if clipping_ratio > 0.001:
        flags.append("possible_clipping")
    if snr_estimate < 1.5:
        flags.append("low_dynamic_contrast")

    # Follows the proposed simple scoring idea but keeps the score capped 0..1.
    quality_score = clamp(rms_int16 / 5000.0, 0.0, 1.0)

    if quality_score >= 0.75:
        quality_label = "high"
    elif quality_score >= 0.45:
        quality_label = "medium"
    elif quality_score >= 0.20:
        quality_label = "low"
    else:
        quality_label = "very_low"

    suitable = quality_score > 0.20 and "near_silent" not in flags

    if not flags:
        flags.append("no_major_audio_quality_flags")

    return {
        "quality_score": round(float(quality_score), 6),
        "quality_label": quality_label,
        "rms_normalized": round(float(rms_norm), 8),
        "rms_int16_equivalent": round(float(rms_int16), 3),
        "peak_normalized": round(float(peak_norm), 8),
        "snr_estimate": round(float(snr_estimate), 6),
        "clipping_ratio": round(float(clipping_ratio), 8),
        "flags": flags,
        "suitable_for_transcription": bool(suitable),
        "note": "Low quality audio should reduce word-level evidence weight in Stage 5, not automatically prove manipulation.",
    }


def analyze_audio(audio_path: Path) -> dict:
    samples, sample_rate = read_wav_mono(audio_path)

    duration = len(samples) / sample_rate if sample_rate > 0 else 0.0
    rms_mean = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
    peak_amplitude = float(np.max(np.abs(samples))) if samples.size else 0.0
    dbfs_mean = rms_dbfs(rms_mean)

    frames = frame_rms(samples, sample_rate, frame_ms=50.0)
    rms_values = np.array([frame["rms"] for frame in frames], dtype=np.float32)

    if rms_values.size:
        dynamic_threshold = float(max(0.006, np.percentile(rms_values, 60) * 0.40))
        active_flags = [bool(value >= dynamic_threshold) for value in rms_values]
    else:
        dynamic_threshold = 0.006
        active_flags = []

    active_regions = merge_boolean_regions(frames, active_flags)
    silence_regions = merge_boolean_regions(frames, [not flag for flag in active_flags])
    active_ratio = float(sum(active_flags) / len(active_flags)) if active_flags else 0.0

    onset_spikes = []
    splice_score = 0.0
    if rms_values.size >= 3:
        diffs = np.abs(np.diff(rms_values))
        diff_mean = float(np.mean(diffs))
        diff_std = float(np.std(diffs))
        spike_threshold = diff_mean + (3.0 * diff_std) + 0.01

        for idx, diff_value in enumerate(diffs):
            if float(diff_value) > spike_threshold:
                onset_spikes.append({
                    "time": round(frames[idx + 1]["start"], 3),
                    "strength": round(float(diff_value), 6),
                })

        if onset_spikes:
            max_spike = max(item["strength"] for item in onset_spikes)
            splice_score = clamp(max_spike / 0.5, 0.0, 1.0)

    audio_quality = assess_audio_quality_from_samples(samples, sample_rate)

    return {
        "sample_rate": sample_rate,
        "audio_duration_seconds": round(duration, 3),
        "rms_mean": round(rms_mean, 8),
        "dbfs_mean": round(dbfs_mean, 3),
        "peak_amplitude": round(peak_amplitude, 8),
        "activity": {
            "active_ratio": round(active_ratio, 4),
            "active_region_count": len(active_regions),
            "silence_region_count": len(silence_regions),
            "active_audio_regions": active_regions,
            "silence_audio_regions": silence_regions,
            "activity_threshold_rms": round(dynamic_threshold, 8),
            "frame_step_seconds": 0.05,
        },
        "onsets": {
            "onset_spike_count": len(onset_spikes),
            "onset_spikes": onset_spikes[:100],
            "splice_score": round(float(splice_score), 6),
        },
        "audio_quality": audio_quality,
    }


def run_stage3(scan_dir: Path) -> dict:
    started_at = time.time()
    audio_path = scan_dir / "audio.wav"
    output_path = scan_dir / "audio_analysis.json"

    result = {
        "stage": "stage_3_audio_analysis",
        "status": None,
        "created_at": now_iso(),
        "scan_dir": str(scan_dir.resolve()),
        "audio_path": str(audio_path.resolve()),
        "output_path": str(output_path.resolve()),
        "applicable": None,
        "reason": None,
        "sample_rate": None,
        "audio_duration_seconds": None,
        "rms_mean": None,
        "dbfs_mean": None,
        "peak_amplitude": None,
        "activity": None,
        "onsets": None,
        "audio_quality": None,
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
            "reason": "audio_wav_not_found",
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    try:
        analysis = analyze_audio(audio_path)
        result.update({
            "status": "success",
            "applicable": True,
            "reason": None,
            **analysis,
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    except Exception as exc:
        result.update({
            "status": "failed",
            "applicable": False,
            "reason": "stage3_audio_analysis_error",
            "error": str(exc),
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def main():
    parser = argparse.ArgumentParser(description="DeepTrace AV Sync Agent — Stage 3 Audio Analysis")
    parser.add_argument("--scan-dir", required=True, help="Path to scan folder inside outputs")
    args = parser.parse_args()

    result = run_stage3(scan_dir=Path(args.scan_dir))

    print("\n==============================")
    print("DeepTrace AV Sync — Stage 3")
    print("==============================")
    print("Status:", result["status"])
    print("Applicable:", result["applicable"])
    print("Reason:", result["reason"])
    print("Scan dir:", result["scan_dir"])
    print("Audio path:", result["audio_path"])

    if result["status"] == "success":
        print("Sample rate:", result["sample_rate"])
        print("Duration:", result["audio_duration_seconds"], "seconds")
        print("RMS mean:", result["rms_mean"])
        print("dBFS mean:", result["dbfs_mean"])
        print("Peak amplitude:", result["peak_amplitude"])
        print("Active ratio:", result["activity"]["active_ratio"])
        print("Active regions:", result["activity"]["active_region_count"])
        print("Silence regions:", result["activity"]["silence_region_count"])
        print("Onset spikes:", result["onsets"]["onset_spike_count"])
        print("Splice score:", result["onsets"]["splice_score"])
        print("Audio quality score:", result["audio_quality"]["quality_score"])
        print("Audio quality label:", result["audio_quality"]["quality_label"])
        print("Audio quality flags:", ", ".join(result["audio_quality"]["flags"]))
        print("Suitable for transcription:", result["audio_quality"]["suitable_for_transcription"])

    print("Output:", result["output_path"])
    print("Processing time:", result["processing_time_seconds"], "seconds")

    if result["error"]:
        print("Error:", result["error"])

    print("==============================\n")

    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()