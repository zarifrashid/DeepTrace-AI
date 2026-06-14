import argparse
import bisect
import json
import math
import time
from pathlib import Path


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default

MIN_WORDS_FOR_RELIABLE_VERDICT = 8
MIN_MOUTH_SAMPLES_FOR_RELIABLE_VERDICT = 15

# Sentinel value written to transcription.json's "engine" field by
# agent4_adapter._ensure_transcription_fallback() when faster-whisper/WhisperX
# is unavailable and pseudo-words are synthesized from audio-activity regions.
# Those "words" are placeholders (literal "speech", probability 0.35) and must
# never be treated as real word-level evidence.
FALLBACK_TRANSCRIPTION_ENGINE = "audio_activity_fallback"

# Calibrated for the balanced multi-signal score.
# 0.28 catches clear AV-sync/energy anomalies like fake2 while keeping current real tests low.
THRESHOLD_MODERATE_SUSPICION = 0.28
THRESHOLD_HIGH_SUSPICION = 0.55


def verdict_from_score(score: float) -> str:
    if score >= THRESHOLD_HIGH_SUSPICION:
        return "high_suspicion"
    if score >= THRESHOLD_MODERATE_SUSPICION:
        return "moderate_suspicion"
    return "low_suspicion"


def confidence_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.45:
        return "medium"
    return "low"

def get_word_evidence_weight(language_probability) -> float:
    """
    Reduces word-level mismatch influence when transcription/language confidence is low.
    This prevents false suspicion when Whisper is unsure about the speech/language.
    """
    lang_prob = safe_float(language_probability, 1.0)

    if lang_prob < 0.50:
        return 0.30

    if lang_prob < 0.75:
        return 0.70

    return 1.00


def get_audio_quality_word_weight(audio_quality: dict) -> float:
    """
    Down-weights transcription/word-level evidence when Stage 3 reports weak
    audio quality. This does not prove fake; it only prevents poor audio from
    creating overconfident word-timing conclusions.
    """
    if not isinstance(audio_quality, dict):
        return 1.0

    quality_score = safe_float(audio_quality.get("quality_score"), 1.0)
    suitable = audio_quality.get("suitable_for_transcription", True)
    flags = audio_quality.get("flags", []) or []

    # Hardest down-weight for near-silent/empty audio.
    if "empty_audio" in flags or "near_silent" in flags:
        return 0.20

    # Very quiet audio still can be useful, but word timestamps are less trusted.
    if suitable is False or "very_quiet_audio" in flags:
        return clamp(0.35 + (quality_score * 0.50), 0.30, 0.70)

    # Normal audio: keep most/all word evidence.
    return clamp(0.70 + (quality_score * 0.30), 0.70, 1.00)


def get_audio_quality_confidence_factor(audio_quality: dict) -> float:
    """
    Confidence reduction factor based on Stage 3 audio quality.
    Poor audio lowers confidence but does not directly force a fake/real verdict.
    """
    if not isinstance(audio_quality, dict):
        return 1.0

    quality_score = safe_float(audio_quality.get("quality_score"), 1.0)
    suitable = audio_quality.get("suitable_for_transcription", True)
    flags = audio_quality.get("flags", []) or []

    if "empty_audio" in flags or "near_silent" in flags:
        return 0.35

    if suitable is False or "very_quiet_audio" in flags:
        return clamp(0.50 + (quality_score * 0.40), 0.45, 0.75)

    return clamp(0.75 + (quality_score * 0.25), 0.75, 1.00)


def energy_suspicion_from_correlation(audio_energy_correlation_score, signal_available: bool) -> float:
    """
    Converts audio-energy vs mouth-aperture correlation into a calibrated
    suspicion signal. Near-zero correlation is strong evidence that mouth
    movement is not following the audio envelope.

    If the energy signal is unavailable/neutral, return 0.0 instead of
    redistributing the weight. This prevents real short/low-variance clips from
    being over-penalized by offset artifacts.
    """
    if not signal_available:
        return 0.0

    corr = safe_float(audio_energy_correlation_score, 0.5)

    if corr < 0.15:
        return 0.85
    if corr < 0.30:
        return 0.60
    if corr < 0.45:
        return 0.35

    return clamp(1.0 - corr, 0.0, 1.0)


def offset_suspicion_from_seconds(estimated_offset_seconds) -> float:
    """
    Tiered offset suspicion. Small offsets are common/tolerable; larger offsets
    become suspicious. This is intentionally tiered rather than linear so that
    small real-video timing jitter does not dominate the final verdict.
    """
    if estimated_offset_seconds is None:
        return 0.0

    offset = abs(safe_float(estimated_offset_seconds, 0.0))

    if offset > 1.5:
        return 0.80
    if offset > 0.8:
        return 0.55
    if offset > 0.4:
        return 0.30

    return 0.10



CLOSED_MOUTH_PREFIXES = (
    # English / Latin script closed-mouth or low-aperture starts
    "m", "b", "p", "f", "v", "th", "ph",

    # Bangla bilabial/labiodental letters
    "ম", "ব", "প", "ফ", "ভ",

    # Urdu/Arabic-script common labial letters
    "م", "ب", "پ", "ف", "و",
)


def normalize_word_for_phoneme_check(word: str) -> str:
    """
    Cleans punctuation before checking the first visible sound/letter.
    Works for English, Bangla, and Urdu/Arabic-script words.
    """
    return str(word).strip().lower().strip(
        " \t\r\n.,!?;:\"'()[]{}<>،۔؟…“”‘’`"
    )


def uses_closed_mouth_prefix(word: str) -> bool:
    """
    Lightweight closed-mouth phoneme compensation.
    Some words naturally start with closed-mouth or low-aperture sounds.
    For these words, lower mouth opening should be punished less.
    """
    token = normalize_word_for_phoneme_check(word)

    if not token:
        return False

    return token.startswith(CLOSED_MOUTH_PREFIXES)


def get_mouth_support_thresholds(word: str) -> dict:
    """
    Returns mouth-support thresholds for word-level sync labeling.

    Default words:
      mouth_support >= 0.65 -> matched
      mouth_support >= 0.35 -> weak_match
      otherwise -> mismatch

    Closed-mouth / low-aperture words:
      mouth_support >= 0.50 -> matched
      mouth_support >= 0.20 -> weak_match
      otherwise -> mismatch
    """
    if uses_closed_mouth_prefix(word):
        return {
            "phoneme_compensation_applied": True,
            "matched_threshold": 0.50,
            "weak_threshold": 0.20,
        }

    return {
        "phoneme_compensation_applied": False,
        "matched_threshold": 0.65,
        "weak_threshold": 0.35,
    }


def max_consecutive_mismatch_streak(word_alignment: list[dict]) -> int:
    """
    Counts the longest consecutive run of strong mismatch words.
    Consecutive mismatches are stronger forensic evidence than isolated mismatches.
    """
    max_streak = 0
    current_streak = 0

    for item in word_alignment:
        if item.get("sync_label") == "mismatch":
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return max_streak



def mean_value(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def std_value(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = mean_value(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(variance)


def pearson_correlation(x_values: list[float], y_values: list[float]) -> float | None:
    """
    Pure-Python Pearson correlation. Avoids adding scipy as a dependency.
    Returns None when one timeline has too little variance.
    """
    n = min(len(x_values), len(y_values))

    if n < 3:
        return None

    x = x_values[:n]
    y = y_values[:n]

    mean_x = mean_value(x)
    mean_y = mean_value(y)

    centered_x = [value - mean_x for value in x]
    centered_y = [value - mean_y for value in y]

    denom_x = math.sqrt(sum(value ** 2 for value in centered_x))
    denom_y = math.sqrt(sum(value ** 2 for value in centered_y))

    if denom_x <= 1e-8 or denom_y <= 1e-8:
        return None

    numerator = sum(a * b for a, b in zip(centered_x, centered_y))
    return numerator / (denom_x * denom_y)


def is_time_inside_regions(time_value: float, regions: list[dict]) -> bool:
    for region in regions:
        start = safe_float(region.get("start"))
        end = safe_float(region.get("end"))

        if start is None or end is None:
            continue

        if start <= time_value <= end:
            return True

    return False


def build_audio_energy_timeline(audio_analysis: dict, duration: float, step: float = 0.1) -> list[dict]:
    """
    Builds an audio-energy/activity timeline from Stage 3 active audio regions.

    Stage 3 currently stores active regions rather than every RMS frame, so this
    uses a speech/activity proxy:
      active region   -> 1.0
      inactive region -> 0.0

    This still gives an independent Signal B that does not require transcription.
    """
    activity = audio_analysis.get("activity", {}) or {}
    active_regions = activity.get("active_audio_regions", []) or []

    timeline = []
    t = 0.0

    while t <= duration:
        center_time = t + (step / 2.0)
        active = is_time_inside_regions(center_time, active_regions)

        timeline.append({
            "time": round(t, 3),
            "audio_energy": 1.0 if active else 0.0,
        })

        t += step

    return timeline


def build_mouth_aperture_timeline(mouth_samples: list[dict], duration: float, step: float = 0.1) -> list[dict]:
    timeline = []
    t = 0.0

    times, scores = build_mouth_time_index(mouth_samples)

    while t <= duration:
        mouth_score = nearest_mouth_score_indexed(times, scores, t)

        if mouth_score is None:
            mouth_score = 0.0

        timeline.append({
            "time": round(t, 3),
            "mouth_aperture": round(clamp(mouth_score, 0.0, 1.0), 6),
        })

        t += step

    return timeline


def calculate_audio_energy_correlation(
    audio_analysis: dict,
    mouth_samples: list[dict],
    duration: float,
    step: float = 0.1,
) -> dict:
    """
    Signal B: compares audio activity/energy against mouth aperture over time.

    This signal is independent of word timestamps. It is useful when transcription
    confidence is low or the language is unclear. If the audio activity timeline
    has almost no variance, the signal is marked unavailable so it does not
    unfairly inflate or reduce the final score.

    NOTE on "raw_energy_correlation_diagnostic": this value is a simple
    `1.0 - correlation` mapping computed here for diagnostic/explanatory purposes
    only. It is NOT the value used to compute the final score — the score uses
    `calibrated_audio_energy_suspicion`, which is derived from
    `energy_suspicion_from_correlation()` via a different (tiered) formula. Do not
    confuse the two when reading evidence output.
    """
    if duration <= 0 or not mouth_samples:
        return {
            "audio_energy_correlation_score": 0.5,
            "raw_energy_correlation_diagnostic": 0.0,
            "audio_energy_signal_available": False,
            "audio_energy_signal_weight": 0.0,
            "audio_energy_timeline_points": 0,
            "audio_energy_timeline_step_seconds": step,
            "audio_energy_method": "not_enough_data",
            "audio_energy_note": "Audio-energy signal unavailable because duration or mouth samples were missing.",
        }

    audio_timeline = build_audio_energy_timeline(audio_analysis, duration, step)
    mouth_timeline = build_mouth_aperture_timeline(mouth_samples, duration, step)

    min_len = min(len(audio_timeline), len(mouth_timeline))

    audio_values = [item["audio_energy"] for item in audio_timeline[:min_len]]
    mouth_values = [item["mouth_aperture"] for item in mouth_timeline[:min_len]]

    audio_std = std_value(audio_values)
    mouth_std = std_value(mouth_values)

    if min_len < 3 or audio_std < 0.001 or mouth_std < 0.001:
        return {
            "audio_energy_correlation_score": 0.5,
            "raw_energy_correlation_diagnostic": 0.0,
            "audio_energy_signal_available": False,
            "audio_energy_signal_weight": 0.0,
            "audio_energy_timeline_points": min_len,
            "audio_energy_timeline_step_seconds": step,
            "audio_energy_method": "neutral_low_variance",
            "audio_energy_note": "Audio-energy signal was neutral because audio or mouth activity had too little variance.",
        }

    corr = pearson_correlation(audio_values, mouth_values)

    if corr is None:
        return {
            "audio_energy_correlation_score": 0.5,
            "raw_energy_correlation_diagnostic": 0.0,
            "audio_energy_signal_available": False,
            "audio_energy_signal_weight": 0.0,
            "audio_energy_timeline_points": min_len,
            "audio_energy_timeline_step_seconds": step,
            "audio_energy_method": "neutral_correlation_unavailable",
            "audio_energy_note": "Audio-energy correlation could not be calculated reliably.",
        }

    positive_corr = clamp(corr, 0.0, 1.0)
    # Diagnostic-only mapping (NOT used for scoring — see function docstring).
    raw_energy_correlation_diagnostic = clamp(1.0 - positive_corr, 0.0, 1.0)

    return {
        "audio_energy_correlation_score": round(positive_corr, 6),
        "audio_energy_raw_correlation": round(corr, 6),
        "raw_energy_correlation_diagnostic": round(raw_energy_correlation_diagnostic, 6),
        "audio_energy_signal_available": True,
        "audio_energy_signal_weight": 1.0,
        "audio_energy_timeline_points": min_len,
        "audio_energy_timeline_step_seconds": step,
        "audio_energy_method": "active_audio_regions_vs_mouth_aperture_pearson",
        "audio_energy_note": "Signal B compared Stage 3 audio activity regions with mouth aperture over time.",
    }


def get_mouth_samples(mouth_analysis: dict) -> list[dict]:
    samples = []

    for frame in mouth_analysis.get("frames", []):
        if frame.get("face_detected") is not True:
            continue

        t = safe_float(frame.get("timestamp_seconds"))
        score = safe_float(frame.get("mouth_open_score"))

        if t is None or score is None:
            continue

        samples.append({
            "time": t,
            "mouth_open_score": clamp(score, 0.0, 1.0),
        })

    samples.sort(key=lambda item: item["time"])
    return samples


def get_words(transcription: dict) -> list[dict]:
    words = []

    for item in transcription.get("words", []):
        word = str(item.get("word", "")).strip()
        start = safe_float(item.get("start"))
        end = safe_float(item.get("end"))

        if not word or start is None or end is None:
            continue

        if end < start:
            continue

        words.append({
            "word": word,
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "probability": safe_float(item.get("probability"), safe_float(item.get("score"), None)),
        })

    words.sort(key=lambda item: item["start"])
    return words


def nearest_mouth_score(samples: list[dict], target_time: float) -> float | None:
    if not samples:
        return None

    best = min(samples, key=lambda item: abs(item["time"] - target_time))
    return best["mouth_open_score"]


def build_mouth_time_index(samples: list[dict]) -> tuple[list[float], list[float]]:
    """Pre-compute parallel (times, scores) lists for O(log n) nearest lookups.

    `get_mouth_samples()` already returns `samples` sorted by `time`, so this
    is just a cheap O(n) extraction. Used together with
    `nearest_mouth_score_indexed()` to avoid the O(n) `min(...)` scan in
    `nearest_mouth_score()` when it is called many times in a loop (e.g. once
    per timeline point, or once per (offset candidate x timeline point) in
    `estimate_offset_seconds`).
    """
    times = [item["time"] for item in samples]
    scores = [item["mouth_open_score"] for item in samples]
    return times, scores


def nearest_mouth_score_indexed(times: list[float], scores: list[float], target_time: float) -> float | None:
    """O(log n) equivalent of `nearest_mouth_score()` using a pre-sorted index.

    `times`/`scores` must come from `build_mouth_time_index()` (i.e. `times`
    sorted ascending, same order as `scores`).
    """
    if not times:
        return None

    pos = bisect.bisect_left(times, target_time)

    if pos == 0:
        return scores[0]
    if pos == len(times):
        return scores[-1]

    before_time = times[pos - 1]
    after_time = times[pos]

    if (target_time - before_time) <= (after_time - target_time):
        return scores[pos - 1]
    return scores[pos]


def mouth_scores_in_window(samples: list[dict], start: float, end: float) -> list[float]:
    """
    Returns only mouth samples that genuinely fall inside the requested window.
    No nearest-frame fallback is used here because nearest fallback can wrongly
    score a word using mouth movement from another word/phoneme.
    """
    return [
        item["mouth_open_score"]
        for item in samples
        if start <= item["time"] <= end
    ]


def get_mouth_score_for_word(
    word_start: float,
    word_end: float,
    mouth_samples: list[dict],
    padding_seconds: float = 0.0,
) -> dict:
    """
    Validates word-level mouth evidence.

    Only mouth samples inside the word window are used. If no sample exists in
    the word window, the word is marked as unsampled instead of being treated as
    a mismatch. This prevents false positives on short words or low-FPS scans.
    """
    start = max(0.0, word_start - padding_seconds)
    end = word_end + padding_seconds

    scores = mouth_scores_in_window(mouth_samples, start, end)

    if not scores:
        return {
            "sample_count": 0,
            "scores": [],
            "max_score": None,
            "avg_score": None,
            "mouth_support": None,
            "mismatch_score": None,
            "sync_label": "unsampled",
            "window_start": round(start, 3),
            "window_end": round(end, 3),
        }

    max_score = max(scores)
    avg_score = sum(scores) / len(scores)
    mouth_support = clamp((max_score * 0.7) + (avg_score * 0.3), 0.0, 1.0)
    mismatch_score = clamp(1.0 - mouth_support, 0.0, 1.0)

    return {
        "sample_count": len(scores),
        "scores": scores,
        "max_score": max_score,
        "avg_score": avg_score,
        "mouth_support": mouth_support,
        "mismatch_score": mismatch_score,
        "sync_label": None,  # Filled later after phoneme-aware thresholds.
        "window_start": round(start, 3),
        "window_end": round(end, 3),
    }


def estimate_word_alignment(words: list[dict], mouth_samples: list[dict]) -> list[dict]:
    results = []

    for word in words:
        # Per-word validation: use the true word window first.
        # If a word has no mouth sample inside its own timestamp range, it is
        # marked as unsampled rather than borrowing a nearby frame.
        WORD_ALIGNMENT_PADDING_SECONDS = 0.0

        mouth_result = get_mouth_score_for_word(
            word_start=word["start"],
            word_end=word["end"],
            mouth_samples=mouth_samples,
            padding_seconds=WORD_ALIGNMENT_PADDING_SECONDS,
        )

        thresholds = get_mouth_support_thresholds(word["word"])
        phoneme_compensation_applied = thresholds["phoneme_compensation_applied"]
        matched_threshold = thresholds["matched_threshold"]
        weak_threshold = thresholds["weak_threshold"]

        if mouth_result["sample_count"] == 0:
            results.append({
                **word,
                "mouth_support": None,
                "max_mouth_open_score": None,
                "avg_mouth_open_score": None,
                "sync_label": "unsampled",
                "mismatch_score": None,
                "mouth_sample_count": 0,
                "sample_window_start": mouth_result["window_start"],
                "sample_window_end": mouth_result["window_end"],
                "phoneme_compensation_applied": phoneme_compensation_applied,
                "matched_threshold": matched_threshold,
                "weak_threshold": weak_threshold,
            })
            continue

        mouth_support = mouth_result["mouth_support"]
        mismatch_score = mouth_result["mismatch_score"]
        max_score = mouth_result["max_score"]
        avg_score = mouth_result["avg_score"]

        if mouth_support >= matched_threshold:
            sync_label = "matched"
        elif mouth_support >= weak_threshold:
            sync_label = "weak_match"
        else:
            sync_label = "mismatch"

        results.append({
            **word,
            "mouth_support": round(mouth_support, 6),
            "max_mouth_open_score": round(max_score, 6),
            "avg_mouth_open_score": round(avg_score, 6),
            "sync_label": sync_label,
            "mismatch_score": round(mismatch_score, 6),
            "mouth_sample_count": mouth_result["sample_count"],
            "sample_window_start": mouth_result["window_start"],
            "sample_window_end": mouth_result["window_end"],
            "phoneme_compensation_applied": phoneme_compensation_applied,
            "matched_threshold": matched_threshold,
            "weak_threshold": weak_threshold,
        })

    return results


def build_timeline_from_words(words: list[dict], duration: float, step: float = 0.1) -> list[dict]:
    timeline = []
    t = 0.0

    while t <= duration:
        active = any(word["start"] <= t <= word["end"] for word in words)
        timeline.append({
            "time": round(t, 3),
            "speech_active": 1.0 if active else 0.0,
        })
        t += step

    return timeline


def interpolate_mouth_activity(mouth_samples: list[dict], duration: float, step: float = 0.1) -> list[dict]:
    timeline = []
    t = 0.0

    times, scores_index = build_mouth_time_index(mouth_samples)

    while t <= duration:
        score = nearest_mouth_score_indexed(times, scores_index, t)

        if score is None:
            score = 0.0

        timeline.append({
            "time": round(t, 3),
            "mouth_activity": round(score, 6),
        })
        t += step

    return timeline


def estimate_offset_seconds(words: list[dict], mouth_samples: list[dict], duration: float) -> dict:
    """
    Adaptive fine-resolution offset search.

    Searches from -2.0s to +2.0s in 0.05s increments and chooses the offset
    that maximizes speech-vs-mouth timeline similarity. Positive offset means
    the mouth appears delayed compared to speech.
    """
    if not words or not mouth_samples or duration <= 0:
        return {
            "estimated_offset_seconds": None,
            "correlation_score": 0.0,
            "method": "not_enough_data",
            "offset_search_range_seconds": 0.0,
            "offset_search_step_seconds": None,
            "offset_candidate_count": 0,
        }

    # 50ms resolution gives better timing detail than the old 100ms search.
    step = 0.05
    max_offset_seconds = 2.0
    offset_step_seconds = 0.05

    speech_timeline = build_timeline_from_words(words, duration, step)

    # Pre-sort mouth samples by time once (get_mouth_samples already returns
    # them sorted, but build_mouth_time_index is cheap/idempotent) so that
    # every nearest-sample lookup below can use an O(log n) bisect instead of
    # an O(n) linear `min(...)` scan. This turns the offset search from
    # O(offset_candidates * timeline_points * mouth_samples) into
    # O(offset_candidates * timeline_points * log(mouth_samples)).
    times, scores_index = build_mouth_time_index(mouth_samples)

    best_offset = 0.0
    best_score = -1.0
    offset_candidate_count = 0

    # Search offsets from -2.0s to +2.0s in 0.05s increments.
    start_step = int(round(-max_offset_seconds / offset_step_seconds))
    end_step = int(round(max_offset_seconds / offset_step_seconds))

    for offset_index in range(start_step, end_step + 1):
        offset = round(offset_index * offset_step_seconds, 3)
        shifted_scores = []

        for item in speech_timeline:
            speech_value = item["speech_active"]
            shifted_time = item["time"] + offset
            mouth_score = nearest_mouth_score_indexed(times, scores_index, shifted_time)

            if mouth_score is None:
                mouth_score = 0.0

            # Similarity logic:
            # - speech-active moments should have high mouth activity
            # - speech-inactive moments should have lower mouth activity
            if speech_value >= 0.5:
                similarity = mouth_score
            else:
                similarity = 1.0 - mouth_score

            shifted_scores.append(similarity)

        score = sum(shifted_scores) / len(shifted_scores) if shifted_scores else 0.0
        offset_candidate_count += 1

        if score > best_score:
            best_score = score
            best_offset = offset

    return {
        "estimated_offset_seconds": round(best_offset, 3),
        "correlation_score": round(clamp(best_score, 0.0, 1.0), 6),
        "method": "adaptive_fine_timeline_search_0.05s_step",
        "offset_search_range_seconds": max_offset_seconds,
        "offset_search_step_seconds": offset_step_seconds,
        "offset_candidate_count": offset_candidate_count,
    }


def run_stage5(scan_dir: Path) -> dict:
    started_at = time.time()

    mouth_path = scan_dir / "mouth_analysis.json"
    audio_path = scan_dir / "audio_analysis.json"
    transcription_path = scan_dir / "transcription.json"
    output_path = scan_dir / "av_sync_result.json"

    result = {
        "stage": "stage_5_audio_visual_sync_comparison",
        "status": None,
        "created_at": now_iso(),
        "scan_dir": str(scan_dir.resolve()),
        "required_inputs": {
            "mouth_analysis": str(mouth_path.resolve()),
            "audio_analysis": str(audio_path.resolve()),
            "transcription": str(transcription_path.resolve()),
        },
        "output_path": str(output_path.resolve()),
        "applicable": None,
        "reason": None,
        "score": None,
        "verdict": None,
        "confidence": None,
        "confidence_label": None,
        "evidence": None,
        "word_alignment": [],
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

    missing_files = []

    for path in [mouth_path, audio_path, transcription_path]:
        if not path.exists():
            missing_files.append(path.name)

    if missing_files:
        result.update({
            "status": "not_ready",
            "applicable": False,
            "reason": "missing_required_stage_outputs",
            "error": f"Missing files: {', '.join(missing_files)}",
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    try:
        mouth_analysis = load_json(mouth_path)
        audio_analysis = load_json(audio_path)
        transcription = load_json(transcription_path)

        if audio_analysis.get("applicable") is False:
            result.update({
                "status": "not_applicable",
                "applicable": False,
                "reason": "audio_not_applicable",
                "processing_time_seconds": round(time.time() - started_at, 3),
            })
            output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            return result

        mouth_samples = get_mouth_samples(mouth_analysis)
        words = get_words(transcription)

        if not mouth_samples:
            result.update({
                "status": "not_applicable",
                "applicable": False,
                "reason": "no_mouth_samples",
                "processing_time_seconds": round(time.time() - started_at, 3),
            })
            output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            return result

        if not words:
            result.update({
                "status": "not_applicable",
                "applicable": False,
                "reason": "no_word_timestamps",
                "processing_time_seconds": round(time.time() - started_at, 3),
            })
            output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            return result

        word_count = len(words)
        mouth_sample_count = len(mouth_samples)

        face_detection_rate = safe_float(
            mouth_analysis.get("summary", {}).get("face_detection_rate"),
            0.0,
        )

        language_probability = safe_float(
            transcription.get("language_probability"),
            None,
        )

        has_minimum_evidence = (
            word_count >= MIN_WORDS_FOR_RELIABLE_VERDICT
            and mouth_sample_count >= MIN_MOUTH_SAMPLES_FOR_RELIABLE_VERDICT
        )

        word_evidence_amount = clamp(
            word_count / MIN_WORDS_FOR_RELIABLE_VERDICT,
            0.0,
            1.0,
        )

        mouth_evidence_amount = clamp(
            mouth_sample_count / MIN_MOUTH_SAMPLES_FOR_RELIABLE_VERDICT,
            0.0,
            1.0,
        )

        evidence_reliability_factor = min(word_evidence_amount, mouth_evidence_amount)

        # transcription.json's "engine" is set to FALLBACK_TRANSCRIPTION_ENGINE by
        # agent4_adapter._ensure_transcription_fallback() when faster-whisper/WhisperX
        # is unavailable. In that case the "words" are synthesized placeholders
        # (literal "speech", probability 0.35) derived from audio-activity regions,
        # not real transcription. They must never be treated as reliable word-level
        # evidence, regardless of how many placeholder words there are.
        transcription_is_placeholder = transcription.get("engine") == FALLBACK_TRANSCRIPTION_ENGINE

        if transcription_is_placeholder:
            evidence_quality = "limited"
            evidence_note = (
                f"Transcription engine reported '{transcription.get('engine')}': word timestamps are "
                f"synthesized placeholders derived from audio-activity regions, not a real transcript. "
                f"Word-level mismatch evidence is excluded from the score and evidence quality is "
                f"forced to 'limited' regardless of word_count ({word_count})."
            )
        elif has_minimum_evidence:
            evidence_quality = "sufficient"
            evidence_note = "Enough word and mouth evidence was available for a reliable AV-sync score."
        else:
            evidence_quality = "limited"
            evidence_note = (
                f"Only {word_count} words and {mouth_sample_count} mouth samples analyzed. "
                f"Minimum recommended evidence is {MIN_WORDS_FOR_RELIABLE_VERDICT} words and "
                f"{MIN_MOUTH_SAMPLES_FOR_RELIABLE_VERDICT} mouth samples. "
                f"A numeric score is still provided, but confidence is reduced."
            )

        duration_candidates = [
            safe_float(audio_analysis.get("audio_duration_seconds")),
            safe_float(transcription.get("duration_seconds")),
            max([word["end"] for word in words]) if words else None,
            max([sample["time"] for sample in mouth_samples]) if mouth_samples else None,
        ]

        duration = max([x for x in duration_candidates if x is not None] or [0.0])

        word_alignment = estimate_word_alignment(words, mouth_samples)

        valid_word_scores = [
            item["mismatch_score"]
            for item in word_alignment
            if item.get("mismatch_score") is not None
        ]

        avg_word_mismatch = sum(valid_word_scores) / len(valid_word_scores) if valid_word_scores else 1.0

        sampled_word_alignment = [
            item for item in word_alignment
            if item.get("mismatch_score") is not None
        ]

        unsampled_words = [
            item for item in word_alignment
            if item.get("sync_label") == "unsampled"
        ]

        mismatch_words = [
            item for item in sampled_word_alignment
            if item.get("sync_label") == "mismatch"
        ]

        weak_words = [
            item for item in sampled_word_alignment
            if item.get("sync_label") == "weak_match"
        ]

        phoneme_compensated_words = [
            item for item in word_alignment
            if item.get("phoneme_compensation_applied") is True
        ]

        sampled_word_count = len(sampled_word_alignment)
        unsampled_word_count = len(unsampled_words)
        word_sample_coverage = sampled_word_count / len(word_alignment) if word_alignment else 0.0

        mismatch_ratio = len(mismatch_words) / sampled_word_count if sampled_word_count else 1.0
        weak_ratio = len(weak_words) / sampled_word_count if sampled_word_count else 0.0

        max_mismatch_streak = max_consecutive_mismatch_streak(sampled_word_alignment)
        cluster_suspicion = clamp(
            (max_mismatch_streak - 1) / 3.0,
            0.0,
            1.0,
        )

        offset_result = estimate_offset_seconds(words, mouth_samples, duration)

        estimated_offset = offset_result.get("estimated_offset_seconds")
        correlation_score = offset_result.get("correlation_score", 0.0)
        offset_search_method = offset_result.get("method")
        offset_search_range_seconds = offset_result.get("offset_search_range_seconds")
        offset_search_step_seconds = offset_result.get("offset_search_step_seconds")
        offset_candidate_count = offset_result.get("offset_candidate_count")

        offset_suspicion = offset_suspicion_from_seconds(estimated_offset)

        energy_result = calculate_audio_energy_correlation(
            audio_analysis=audio_analysis,
            mouth_samples=mouth_samples,
            duration=duration,
            step=0.1,
        )

        audio_energy_correlation_score = energy_result.get("audio_energy_correlation_score", 0.5)
        # Diagnostic-only; NOT used for scoring. See calculate_audio_energy_correlation().
        raw_energy_correlation_diagnostic = energy_result.get("raw_energy_correlation_diagnostic", 0.0)
        audio_energy_signal_weight = energy_result.get("audio_energy_signal_weight", 0.0)

        language_probability = safe_float(transcription.get("language_probability"), 1.0)

        language_word_evidence_weight = get_word_evidence_weight(language_probability)
        audio_quality = audio_analysis.get("audio_quality", {}) or {}
        audio_quality_word_weight = get_audio_quality_word_weight(audio_quality)
        audio_quality_confidence_factor = get_audio_quality_confidence_factor(audio_quality)

        # Final word evidence weight combines transcription/language confidence
        # with Stage 3 audio quality.
        word_evidence_weight = clamp(
            language_word_evidence_weight * audio_quality_word_weight,
            0.0,
            1.0,
        )

        raw_avg_word_mismatch = avg_word_mismatch
        weighted_avg_word_mismatch = clamp(
            raw_avg_word_mismatch * word_evidence_weight,
            0.0,
            1.0,
        )

        raw_mismatch_ratio = mismatch_ratio
        weighted_mismatch_ratio = clamp(
            raw_mismatch_ratio * word_evidence_weight,
            0.0,
            1.0,
        )

        language_uncertainty = clamp(1.0 - language_word_evidence_weight, 0.0, 1.0)

        # Signal A: word-level alignment suspicion.
        # Kept for explanation/debugging and still used as part of the balanced score.
        word_alignment_suspicion = (
            (weighted_avg_word_mismatch * 0.45) +
            (weighted_mismatch_ratio * 0.25) +
            (cluster_suspicion * 0.15) +
            (offset_suspicion * 0.10) +
            ((1.0 - correlation_score) * 0.05)
        )
        word_alignment_suspicion = clamp(word_alignment_suspicion, 0.0, 1.0)

        # Balanced multi-signal fusion.
        # This fixes the previous problem where good word-level lip sync could drown
        # out a strong audio-energy anomaly, especially for well lip-synced fakes.
        timeline_suspicion = clamp(1.0 - correlation_score, 0.0, 1.0)
        calibrated_audio_energy_suspicion = energy_suspicion_from_correlation(
            audio_energy_correlation_score,
            bool(energy_result.get("audio_energy_signal_available")),
        )

        # Word signal uses actual average word mismatch plus mismatch ratio, both
        # already down-weighted by language confidence and audio quality.
        balanced_word_mismatch_signal = clamp(
            (weighted_avg_word_mismatch * 0.65) +
            (weighted_mismatch_ratio * 0.25) +
            (cluster_suspicion * 0.10),
            0.0,
            1.0,
        )

        # Base weights for the balanced multi-signal fusion. These sum to 1.0.
        WEIGHT_WORD_MISMATCH = 0.25
        WEIGHT_TIMELINE = 0.20
        WEIGHT_AUDIO_ENERGY = 0.35
        WEIGHT_OFFSET = 0.20

        if transcription_is_placeholder:
            # Exclude the word-mismatch signal entirely (placeholder "speech" words
            # carry no real evidence) and redistribute its weight proportionally
            # across the remaining signals so the total weight still sums to 1.0.
            word_weight = 0.0
            remaining_total = WEIGHT_TIMELINE + WEIGHT_AUDIO_ENERGY + WEIGHT_OFFSET
            redistribution = WEIGHT_WORD_MISMATCH / remaining_total
            timeline_weight = WEIGHT_TIMELINE * (1.0 + redistribution)
            audio_energy_weight = WEIGHT_AUDIO_ENERGY * (1.0 + redistribution)
            offset_weight = WEIGHT_OFFSET * (1.0 + redistribution)
            final_score_method = (
                "balanced_fusion_word_excluded_placeholder_transcription_"
                f"timeline{timeline_weight:.4f}_energy{audio_energy_weight:.4f}_"
                f"offset{offset_weight:.4f}_with_0.28_moderate_threshold"
            )
        else:
            word_weight = WEIGHT_WORD_MISMATCH
            timeline_weight = WEIGHT_TIMELINE
            audio_energy_weight = WEIGHT_AUDIO_ENERGY
            offset_weight = WEIGHT_OFFSET
            final_score_method = (
                "balanced_fusion_word25_timeline20_energy35_offset20_"
                "with_0.28_moderate_threshold"
            )

        score = (
            (balanced_word_mismatch_signal * word_weight) +
            (timeline_suspicion * timeline_weight) +
            (calibrated_audio_energy_suspicion * audio_energy_weight) +
            (offset_suspicion * offset_weight)
        )

        score = clamp(score, 0.0, 1.0)

        # Confidence depends on quantity and quality of evidence.
        face_detection_rate = safe_float(
            mouth_analysis.get("summary", {}).get("face_detection_rate"),
            0.0,
        )

        word_count_factor = clamp(len(words) / 8.0, 0.0, 1.0)
        mouth_sample_factor = clamp(len(mouth_samples) / 8.0, 0.0, 1.0)
        language_factor = 1.0 - language_uncertainty

        confidence = (
            (face_detection_rate * 0.35) +
            (word_count_factor * 0.25) +
            (mouth_sample_factor * 0.20) +
            (language_factor * 0.20)
        )

        # Minimum evidence does not remove the score.
        # It only lowers confidence when the video has too few words or mouth samples.
        confidence = confidence * evidence_reliability_factor

        # Per-word sampling coverage also affects confidence. A numeric score is still
        # shown, but confidence is reduced if many words have no mouth samples.
        confidence = confidence * clamp(word_sample_coverage, 0.35, 1.0)

        # Stage 3 audio quality also reduces confidence when speech audio is weak,
        # noisy, clipped, or near-silent.
        confidence = confidence * audio_quality_confidence_factor

        confidence = clamp(confidence, 0.0, 1.0)

        result.update({
            "status": "success",
            "applicable": True,
            "reason": None,
            "score": round(score, 6),
            "verdict": verdict_from_score(score),
            "confidence": round(confidence, 6),
            "confidence_label": confidence_label(confidence),
            "evidence": {
                "duration_seconds": round(duration, 3),
                "threshold_moderate_suspicion": THRESHOLD_MODERATE_SUSPICION,
                "threshold_high_suspicion": THRESHOLD_HIGH_SUSPICION,
                "word_count_analyzed": len(words),
                "mouth_samples_analyzed": len(mouth_samples),
                "sampled_word_count": sampled_word_count,
                "unsampled_word_count": unsampled_word_count,
                "word_sample_coverage": round(word_sample_coverage, 6),
                "per_word_sample_validation_enabled": True,
                "minimum_words_required": MIN_WORDS_FOR_RELIABLE_VERDICT,
                "minimum_mouth_samples_required": MIN_MOUTH_SAMPLES_FOR_RELIABLE_VERDICT,
                "has_minimum_evidence": has_minimum_evidence,
                "evidence_quality": evidence_quality,
                "evidence_reliability_factor": round(evidence_reliability_factor, 6),
                "evidence_note": evidence_note,
                "transcription_engine": transcription.get("engine"),
                "transcription_is_placeholder": transcription_is_placeholder,
                "word_mismatch_signal_excluded_from_score": transcription_is_placeholder,
                "avg_word_mismatch": round(raw_avg_word_mismatch, 6),
                "weighted_avg_word_mismatch": round(weighted_avg_word_mismatch, 6),
                "word_evidence_weight": round(word_evidence_weight, 3),
                "language_word_evidence_weight": round(language_word_evidence_weight, 3),
                "audio_quality_word_weight": round(audio_quality_word_weight, 3),
                "audio_quality_confidence_factor": round(audio_quality_confidence_factor, 3),
                "audio_quality_score": audio_quality.get("quality_score"),
                "audio_quality_label": audio_quality.get("quality_label"),
                "audio_quality_flags": audio_quality.get("flags"),
                "audio_suitable_for_transcription": audio_quality.get("suitable_for_transcription"),
                "mismatch_word_count": len(mismatch_words),
                "weak_match_word_count": len(weak_words),
                "phoneme_compensation_enabled": True,
                "phoneme_compensated_word_count": len(phoneme_compensated_words),
                "mismatch_ratio": round(raw_mismatch_ratio, 6),
                "weighted_mismatch_ratio": round(weighted_mismatch_ratio, 6),
                "max_mismatch_streak": max_mismatch_streak,
                "cluster_suspicion": round(cluster_suspicion, 6),
                "weak_match_ratio": round(weak_ratio, 6),
                "estimated_offset_seconds": estimated_offset,
                "timeline_correlation_score": correlation_score,
                "offset_suspicion": round(offset_suspicion, 6),
                "offset_search_method": offset_search_method,
                "offset_search_range_seconds": offset_search_range_seconds,
                "offset_search_step_seconds": offset_search_step_seconds,
                "offset_candidate_count": offset_candidate_count,
                "word_alignment_suspicion": round(word_alignment_suspicion, 6),
                "balanced_word_mismatch_signal": round(balanced_word_mismatch_signal, 6),
                "timeline_suspicion": round(timeline_suspicion, 6),
                "calibrated_audio_energy_suspicion": round(calibrated_audio_energy_suspicion, 6),
                "audio_energy_correlation_score": audio_energy_correlation_score,
                "raw_energy_correlation_diagnostic": raw_energy_correlation_diagnostic,
                "audio_energy_signal_available": energy_result.get("audio_energy_signal_available"),
                "audio_energy_signal_weight": audio_energy_signal_weight,
                "audio_energy_raw_correlation": energy_result.get("audio_energy_raw_correlation"),
                "audio_energy_timeline_points": energy_result.get("audio_energy_timeline_points"),
                "audio_energy_timeline_step_seconds": energy_result.get("audio_energy_timeline_step_seconds"),
                "audio_energy_method": energy_result.get("audio_energy_method"),
                "audio_energy_note": energy_result.get("audio_energy_note"),
                "final_score_method": final_score_method,
                "score_weights": {
                    "word_mismatch": round(word_weight, 6),
                    "timeline": round(timeline_weight, 6),
                    "audio_energy": round(audio_energy_weight, 6),
                    "offset": round(offset_weight, 6),
                },
                "language": transcription.get("language"),
                "language_probability": language_probability,
                "language_uncertainty_penalty": language_uncertainty,
                "audio_active_ratio": audio_analysis.get("activity", {}).get("active_ratio"),
                "audio_splice_score": audio_analysis.get("onsets", {}).get("splice_score"),
                "method_note": (
                    "Word-level alignment signal EXCLUDED (placeholder transcription engine "
                    f"'{transcription.get('engine')}'): score uses timeline correlation "
                    f"({timeline_weight * 100:.1f}%), audio-energy/mouth correlation "
                    f"({audio_energy_weight * 100:.1f}%), and offset suspicion "
                    f"({offset_weight * 100:.1f}%), plus 50ms adaptive offset search."
                    if transcription_is_placeholder else
                    "Balanced AV-sync score using word-level alignment (25%), timeline correlation (20%), audio-energy/mouth correlation (35%), and offset suspicion (20%), plus 50ms adaptive offset search, language/audio-quality weighting, per-word sample validation, mismatch-cluster scoring, and closed-mouth phoneme compensation."
                ),
            },
            "word_alignment": word_alignment,
            "processing_time_seconds": round(time.time() - started_at, 3),
        })

        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    except Exception as exc:
        result.update({
            "status": "failed",
            "applicable": False,
            "reason": "stage5_sync_comparison_error",
            "error": str(exc),
            "processing_time_seconds": round(time.time() - started_at, 3),
        })
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def main():
    parser = argparse.ArgumentParser(description="DeepTrace AV Sync Agent — Stage 5 AV Sync Comparison")
    parser.add_argument("--scan-dir", required=True, help="Path to scan folder inside outputs")

    args = parser.parse_args()

    result = run_stage5(scan_dir=Path(args.scan_dir))

    print("\n==============================")
    print("DeepTrace AV Sync — Stage 5")
    print("==============================")
    print("Status:", result["status"])
    print("Applicable:", result["applicable"])
    print("Reason:", result["reason"])
    print("Scan dir:", result["scan_dir"])

    if result["status"] == "success":
        print("Score:", result["score"])
        print("Verdict:", result["verdict"])
        print("Moderate threshold:", result["evidence"].get("threshold_moderate_suspicion"))
        print("High threshold:", result["evidence"].get("threshold_high_suspicion"))
        print("Confidence:", result["confidence"])
        print("Confidence label:", result["confidence_label"])
        print("Words analyzed:", result["evidence"]["word_count_analyzed"])
        print("Mouth samples:", result["evidence"]["mouth_samples_analyzed"])
        print("Sampled words:", result["evidence"].get("sampled_word_count"))
        print("Unsampled words:", result["evidence"].get("unsampled_word_count"))
        print("Word sample coverage:", result["evidence"].get("word_sample_coverage"))
        print("Per-word sample validation:", result["evidence"].get("per_word_sample_validation_enabled"))
        print("Evidence quality:", result["evidence"].get("evidence_quality"))
        print("Evidence reliability factor:", result["evidence"].get("evidence_reliability_factor"))
        print("Evidence note:", result["evidence"].get("evidence_note"))
        print("Avg word mismatch:", result["evidence"]["avg_word_mismatch"])
        print("Weighted avg word mismatch:", result["evidence"]["weighted_avg_word_mismatch"])
        print("Word evidence weight:", result["evidence"]["word_evidence_weight"])
        print("Language word evidence weight:", result["evidence"].get("language_word_evidence_weight"))
        print("Audio quality word weight:", result["evidence"].get("audio_quality_word_weight"))
        print("Audio quality confidence factor:", result["evidence"].get("audio_quality_confidence_factor"))
        print("Audio quality score:", result["evidence"].get("audio_quality_score"))
        print("Audio quality label:", result["evidence"].get("audio_quality_label"))
        print("Audio quality flags:", result["evidence"].get("audio_quality_flags"))
        print("Audio suitable for transcription:", result["evidence"].get("audio_suitable_for_transcription"))
        print("Mismatch words:", result["evidence"]["mismatch_word_count"])
        print("Weak match words:", result["evidence"]["weak_match_word_count"])
        print("Max mismatch streak:", result["evidence"].get("max_mismatch_streak"))
        print("Cluster suspicion:", result["evidence"].get("cluster_suspicion"))
        print("Phoneme compensation enabled:", result["evidence"].get("phoneme_compensation_enabled"))
        print("Phoneme compensated words:", result["evidence"].get("phoneme_compensated_word_count"))
        print("Estimated offset:", result["evidence"]["estimated_offset_seconds"])
        print("Timeline correlation:", result["evidence"]["timeline_correlation_score"])
        print("Offset search method:", result["evidence"].get("offset_search_method"))
        print("Offset search step seconds:", result["evidence"].get("offset_search_step_seconds"))
        print("Offset candidate count:", result["evidence"].get("offset_candidate_count"))
        print("Word alignment suspicion:", result["evidence"].get("word_alignment_suspicion"))
        print("Balanced word mismatch signal:", result["evidence"].get("balanced_word_mismatch_signal"))
        print("Timeline suspicion:", result["evidence"].get("timeline_suspicion"))
        print("Audio-energy correlation:", result["evidence"].get("audio_energy_correlation_score"))
        print("Raw energy correlation diagnostic (not used for scoring):", result["evidence"].get("raw_energy_correlation_diagnostic"))
        print("Calibrated audio-energy suspicion:", result["evidence"].get("calibrated_audio_energy_suspicion"))
        print("Audio-energy signal available:", result["evidence"].get("audio_energy_signal_available"))
        print("Audio-energy method:", result["evidence"].get("audio_energy_method"))
        print("Final score method:", result["evidence"].get("final_score_method"))
        print("Language:", result["evidence"]["language"])
        print("Language probability:", result["evidence"]["language_probability"])

        print("\nWord alignment preview:")
        for item in result["word_alignment"][:10]:
            print(
                f'  {item["word"]}: '
                f'{item["start"]}-{item["end"]}s | '
                f'mouth_support={item.get("mouth_support")} | '
                f'samples={item.get("mouth_sample_count")} | '
                f'label={item.get("sync_label")} | '
                f'phoneme_comp={item.get("phoneme_compensation_applied")}'
            )

    print("Output:", result["output_path"])
    print("Processing time:", result["processing_time_seconds"], "seconds")

    if result["error"]:
        print("Error:", result["error"])

    print("==============================\n")

    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()