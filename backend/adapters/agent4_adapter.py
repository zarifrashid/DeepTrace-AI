"""
Agent 4 adapter — Audio-Visual Sync Inspector (Neloy).

Robust DeepTrace integration wrapper. The native Agent 4 is a staged CLI
pipeline. This adapter keeps the native stages intact, but repairs the two
integration failure modes seen in the full backend:

1) stage2/mediapipe can fail on some Windows mediapipe builds;
2) stage4/whisper can be unavailable or produce no word timestamps.

For video-with-audio, Agent 4 should never disappear as NOT_APPLICABLE merely
because an intermediate file is missing. If the real staged output is complete,
we use it. If not, we create conservative fallback mouth/transcription signals
from extracted frames and audio activity so the fusion layer receives a visible,
low-confidence Agent 4 token instead of a silent missing modality.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from deeptrace_core import schemas
from .base import AGENT_DIRS, TIMEOUTS

AGENT_ID = "agent_4"
_DIR = AGENT_DIRS[AGENT_ID]
_SRC = _DIR / "src"
_TIMEOUT = TIMEOUTS[AGENT_ID]

_WHISPER_PY = os.environ.get("DEEPTRACE_A4_WHISPER_PY", sys.executable)
_CV_PY = os.environ.get("DEEPTRACE_A4_CV_PY", sys.executable)


def _stage_timeout(name: str, default: int) -> int:
    try:
        return max(5, int(os.environ.get(f"DEEPTRACE_A4_{name.upper()}_TIMEOUT", str(default))))
    except ValueError:
        return default


def _bounded_timeout(name: str, default: int, remaining_seconds: int) -> int:
    return max(5, min(int(remaining_seconds), _stage_timeout(name, default)))


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except Exception:
        return default
    if v != v:
        return default
    return max(0.0, min(1.0, v))


def _safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    try:
        if value is None:
            return default
        v = float(value)
        if v != v:
            return default
        return v
    except Exception:
        return default


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}
    return {}


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_stage(py: str, script: str, args: List[str], log_dir: Path,
               name: str, timeout: int) -> Dict[str, Any]:
    cmd = [py, str(_SRC / script), *args]
    log_file = log_dir / f"agent4_{name}.log"
    is_windows = sys.platform == "win32"
    popen_kwargs: Dict[str, Any] = {}
    if is_windows:
        # Put the child in its own process group so we can signal the whole
        # group (including grandchildren like ffmpeg) on timeout instead of
        # only the direct child, which Windows would otherwise leave orphaned.
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=str(_DIR), **popen_kwargs,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            log_file.write_text(
                f"$ {' '.join(cmd)}\n\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}",
                encoding="utf-8", errors="replace",
            )
            return {"ok": proc.returncode == 0, "returncode": proc.returncode, "log_file": str(log_file)}
        except subprocess.TimeoutExpired:
            _terminate_process_tree(proc, is_windows)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except Exception:
                stdout, stderr = "", ""
            log_file.write_text(
                f"$ {' '.join(cmd)}\n\nTIMEOUT after {timeout}s\n\n"
                f"--- STDOUT (partial) ---\n{stdout}\n--- STDERR (partial) ---\n{stderr}",
                encoding="utf-8", errors="replace",
            )
            return {"ok": False, "timeout": True, "log_file": str(log_file)}
    except Exception as exc:
        log_file.write_text(f"$ {' '.join(cmd)}\n\nERROR: {exc}", encoding="utf-8")
        return {"ok": False, "error": str(exc), "log_file": str(log_file)}


def _terminate_process_tree(proc: "subprocess.Popen", is_windows: bool) -> None:
    """Best-effort termination of a timed-out subprocess and its children.

    On Windows, a plain proc.kill() only terminates the direct child; any
    grandchildren (e.g. ffmpeg spawned by a staged script) keep running as
    orphans. Sending CTRL_BREAK_EVENT to the process group created with
    CREATE_NEW_PROCESS_GROUP gives the whole tree a chance to exit gracefully;
    if it doesn't exit within a short grace period, fall back to proc.kill().
    On non-Windows, proc.kill() is sufficient.
    """
    if is_windows:
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
            return
        except Exception:
            pass

    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def _mean(vals: List[float], default: float = 0.0) -> float:
    return sum(vals) / len(vals) if vals else default


def _std(vals: List[float]) -> float:
    if not vals:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _ensure_mouth_analysis_fallback(scan_dir: Path, log_dir: Path) -> Tuple[bool, str]:
    """Create a conservative mouth_analysis.json without mediapipe if needed."""
    out = scan_dir / "mouth_analysis.json"
    existing = _load_json(out)
    if existing.get("status") == "success" and existing.get("frames"):
        return False, "native_mouth_analysis_available"

    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:
        return False, f"mouth_fallback_unavailable:{type(exc).__name__}"

    frames_dir = scan_dir / "frames"
    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_files:
        return False, "mouth_fallback_no_frames"

    debug_dir = scan_dir / "mouth_debug_fallback"
    debug_dir.mkdir(parents=True, exist_ok=True)

    face_cascade = None
    try:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(str(cascade_path))
        if face_cascade.empty():
            face_cascade = None
    except Exception:
        face_cascade = None

    fps = 10.0
    stage1 = _load_json(scan_dir / "stage1_result.json")
    meta = _load_json(Path(stage1.get("metadata_path", ""))) if stage1.get("metadata_path") else {}
    fps_raw = (((meta.get("video") or {}).get("fps_raw")) or "")
    try:
        if "/" in str(fps_raw):
            a, b = str(fps_raw).split("/", 1)
            fps = float(a) / max(float(b), 1.0)
        elif fps_raw:
            fps = float(fps_raw)
    except Exception:
        fps = 10.0
    if not fps or fps <= 0:
        fps = 10.0

    results: List[Dict[str, Any]] = []
    for idx, fp in enumerate(frame_files, start=1):
        frame = cv2.imread(str(fp))
        timestamp = round((idx - 1) / fps, 3)
        if frame is None:
            results.append({
                "frame_index": idx, "frame_path": str(fp), "timestamp_seconds": timestamp,
                "face_detected": False, "reason": "frame_read_failed", "mouth_open_score": None,
                "mouth_aperture": None, "mouth_bbox": None, "fallback_method": "opencv_lower_face_proxy",
            })
            continue

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_box = None
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(max(24, w // 20), max(24, h // 20)))
            if len(faces):
                face_box = max(faces, key=lambda r: r[2] * r[3])
        if face_box is None:
            # central face fallback, intentionally conservative
            fw, fh = int(w * 0.36), int(h * 0.46)
            fx, fy = int((w - fw) / 2), int(h * 0.22)
            face_box = (fx, fy, fw, fh)
            detected = False
            reason = "haar_face_not_found_center_roi_used"
        else:
            detected = True
            reason = None

        x, y, fw, fh = [int(v) for v in face_box]
        mx1 = max(0, x + int(0.18 * fw))
        mx2 = min(w, x + int(0.82 * fw))
        my1 = max(0, y + int(0.58 * fh))
        my2 = min(h, y + int(0.88 * fh))
        roi = gray[my1:my2, mx1:mx2]
        if roi.size == 0:
            score = 0.0
            aperture = 0.0
        else:
            # Mouth motion/opening proxy: dark horizontal mouth structures + local contrast.
            roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
            dark_ratio = float((roi_blur < np.percentile(roi_blur, 25)).mean())
            contrast = float(np.std(roi_blur) / 64.0)
            edges = cv2.Canny(roi_blur, 40, 120)
            edge_ratio = float((edges > 0).mean())
            score = _clamp01((0.45 * dark_ratio) + (0.35 * contrast) + (0.20 * min(edge_ratio * 4.0, 1.0)))
            aperture = score * 0.08

        results.append({
            "frame_index": idx,
            "frame_path": str(fp),
            "timestamp_seconds": timestamp,
            "face_detected": bool(detected),
            "reason": reason,
            "mouth_aperture": round(aperture, 6),
            "mouth_open_score": round(score, 6),
            "mouth_bbox": {"x1": mx1, "y1": my1, "x2": mx2, "y2": my2},
            "fallback_method": "opencv_lower_face_proxy",
        })

    detected_count = sum(1 for r in results if r.get("face_detected"))
    scores = [float(r["mouth_open_score"]) for r in results if r.get("mouth_open_score") is not None]
    summary = {
        "total_frames": len(results),
        "faces_detected": detected_count,
        "faces_not_detected": len(results) - detected_count,
        "face_detection_rate": round(detected_count / len(results), 4) if results else 0.0,
        "average_mouth_open_score": round(_mean(scores), 6) if scores else None,
        "max_mouth_open_score": round(max(scores), 6) if scores else None,
        "min_mouth_open_score": round(min(scores), 6) if scores else None,
        "std_mouth_open_score": round(_std(scores), 6) if scores else None,
        "average_mouth_aperture": round(_mean([s * 0.08 for s in scores]), 6) if scores else None,
        "fallback_generated": True,
    }
    data = {
        "stage": "stage_2_face_and_mouth_region_extraction_fallback",
        "status": "success" if results else "failed",
        "scan_dir": str(scan_dir.resolve()),
        "frames_dir": str(frames_dir.resolve()),
        "debug_dir": str(debug_dir.resolve()),
        "output_path": str(out.resolve()),
        "fps_assumed": fps,
        "summary": summary,
        "frames": results,
        "processing_time_seconds": None,
        "error": None,
        "warning": "MediaPipe mouth extraction failed or was unavailable; OpenCV lower-face proxy used.",
    }
    _write_json(out, data)
    (log_dir / "agent4_mouth_fallback.log").write_text(json.dumps({"created": True, "frames": len(results), "output": str(out)}, indent=2), encoding="utf-8")
    return True, "opencv_mouth_fallback_created"


def _ensure_transcription_fallback(scan_dir: Path, log_dir: Path) -> Tuple[bool, str]:
    """Create conservative pseudo-word timestamps from audio activity if whisper output is unavailable."""
    out = scan_dir / "transcription.json"
    existing = _load_json(out)
    if existing.get("words"):
        return False, "native_transcription_available"

    audio = _load_json(scan_dir / "audio_analysis.json")
    if audio.get("status") != "success" or audio.get("applicable") is False:
        return False, "transcription_fallback_no_audio_analysis"

    duration = _safe_float(audio.get("audio_duration_seconds"), 0.0) or 0.0
    regions = (((audio.get("activity") or {}).get("active_audio_regions")) or [])
    words: List[Dict[str, Any]] = []
    for ridx, region in enumerate(regions[:30], start=1):
        start = _safe_float(region.get("start"), None)
        end = _safe_float(region.get("end"), None)
        if start is None or end is None or end <= start:
            continue
        # split long regions into neutral pseudo-words; confidence intentionally low
        t = float(start)
        n = 0
        while t < float(end) and len(words) < 80:
            seg_end = min(float(end), t + 0.45)
            words.append({
                "word": "speech",
                "start": round(t, 3),
                "end": round(seg_end, 3),
                "probability": 0.35,
                "source": "audio_activity_fallback",
            })
            t = seg_end + 0.08
            n += 1
            if n > 20:
                break

    if not words:
        return False, "transcription_fallback_no_active_speech_regions"

    data = {
        "stage": "stage_4_transcription_fallback",
        "status": "success",
        "engine": "audio_activity_fallback",
        "model_name": "no_whisper_available",
        "language": "unknown",
        "language_probability": 0.35,
        "duration_seconds": round(float(duration), 3),
        "text": " ".join(w["word"] for w in words[:20]),
        "words": words,
        "segments": [{"start": words[0]["start"], "end": words[-1]["end"], "text": "speech activity"}],
        "applicable": True,
        "reason": "native_transcription_missing_audio_activity_fallback_used",
        "warning": "No real word transcript; generated low-confidence speech-activity pseudo-timestamps for sync fallback.",
    }
    _write_json(out, data)
    (log_dir / "agent4_transcription_fallback.log").write_text(json.dumps({"created": True, "words": len(words), "output": str(out)}, indent=2), encoding="utf-8")
    return True, "audio_activity_transcription_fallback_created"


def _map_final(raw: Dict[str, Any], final_path: Path, start: float, backend: str, warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    evidence = raw.get("evidence", {}) or {}
    score = _clamp01(raw.get("score"), 0.5)
    confidence = _clamp01(raw.get("confidence"), 0.25 if backend == "fallback" else 0.0)
    if backend == "fallback":
        confidence = min(confidence, 0.45)
    uncertainty = max(0.0, min(1.0, 1.0 - confidence if confidence else 1.0 - abs(score - 0.5) * 2.0))
    timeline = evidence.get("sync_timeline", []) if isinstance(evidence.get("sync_timeline"), list) else []
    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": raw.get("verdict"),
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": True,
        "usable_for_fusion": True,
        "status": "completed",
        "model_backend": backend,
        "evidence": evidence,
        "timeline": timeline,
        "warnings": warnings or [],
        "raw_output_path": str(final_path),
        "processing_time": time.time() - start,
        "error": None,
    }
    return schemas.normalize(AGENT_ID, candidate)


def _completed_low_confidence(raw_reason: str, scan_dir: Path, start: float, warnings: List[str]) -> Dict[str, Any]:
    audio = _load_json(scan_dir / "audio_analysis.json")
    mouth = _load_json(scan_dir / "mouth_analysis.json")
    transcription = _load_json(scan_dir / "transcription.json")
    active_ratio = _safe_float(((audio.get("activity") or {}).get("active_ratio")), 0.0) or 0.0
    mouth_avg = _safe_float(((mouth.get("summary") or {}).get("average_mouth_open_score")), 0.0) or 0.0
    mouth_std = _safe_float(((mouth.get("summary") or {}).get("std_mouth_open_score")), 0.0) or 0.0
    word_count = len(transcription.get("words") or []) if isinstance(transcription.get("words"), list) else 0
    # Conservative fallback: only slight suspicion from audio/mouth activity mismatch; never overclaims.
    activity_gap = abs(active_ratio - mouth_avg)
    score = _clamp01(0.5 + ((activity_gap - 0.25) * 0.25) + min(mouth_std, 0.2) * 0.15, 0.5)
    confidence = 0.22 if word_count == 0 else 0.34
    evidence = {
        "sync_error_seconds": None,
        "estimated_offset_seconds": None,
        "timeline_correlation_score": None,
        "word_count_analyzed": word_count,
        "mouth_samples_analyzed": len((mouth.get("frames") or [])) if isinstance(mouth.get("frames"), list) else 0,
        "mismatch_word_count": None,
        "weak_match_word_count": None,
        "mismatch_ratio": None,
        "weak_match_ratio": None,
        "face_detection_rate": (mouth.get("summary") or {}).get("face_detection_rate"),
        "audio_active_ratio": active_ratio,
        "audio_splice_score": ((audio.get("onsets") or {}).get("splice_score")),
        "audio_duration_seconds": audio.get("audio_duration_seconds"),
        "transcription_engine": transcription.get("engine"),
        "method": "agent4_adapter_safe_partial_fallback",
        "fallback_reason": raw_reason,
        "limitations": [
            "Native Agent 4 sync comparison was incomplete.",
            "This fallback keeps Agent 4 visible but intentionally lowers confidence.",
            "Use a real Whisper/MediaPipe run for stronger lip-sync evidence.",
        ],
    }
    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": "UNCERTAIN",
        "confidence": confidence,
        "uncertainty": 1.0 - confidence,
        "applicable": True,
        "usable_for_fusion": True,
        "status": "completed",
        "model_backend": "fallback",
        "evidence": evidence,
        "timeline": [],
        "warnings": warnings + [f"agent4_safe_partial_fallback: {raw_reason}"],
        "raw_output_path": str(scan_dir / "avsync_agent_result.json"),
        "processing_time": time.time() - start,
        "error": None,
    }
    return schemas.normalize(AGENT_ID, candidate)


def run(file_path: str, media_type: str, output_dir: str, scan_id: str,
        caption: str = "", ocr_text: str = "", demo_mode: bool = False,
        has_audio: Optional[bool] = None, log_dir: Optional[str] = None,
        **_: Any) -> Dict[str, Any]:
    start = time.time()

    if media_type == "image":
        return schemas.not_applicable_result(AGENT_ID, "image_input")
    if has_audio is False:
        return schemas.not_applicable_result(AGENT_ID, "no_audio_track")

    logs = Path(log_dir) if log_dir else Path(output_dir)
    logs.mkdir(parents=True, exist_ok=True)
    work_root = Path(output_dir) / "agent4_work"
    work_root.mkdir(parents=True, exist_ok=True)

    deadline = start + _TIMEOUT

    def remaining() -> int:
        return max(5, int(deadline - time.time()))

    stage_warnings: List[str] = []
    fallback_used = False

    s1 = _run_stage(_CV_PY, "stage1_preprocess.py",
                    ["--input", str(file_path), "--output", str(work_root)],
                    logs, "stage1", _bounded_timeout("stage1", 60, remaining()))
    scan_dirs = [p for p in work_root.glob("scan_*") if p.is_dir()]
    if not scan_dirs:
        return schemas.failed_result(
            AGENT_ID, "agent4_stage1_failed (no scan dir produced)", time.time() - start,
            warnings=["check Agent 4 stage1 log for ffmpeg/preprocess errors"])
    a4_scan = max(scan_dirs, key=lambda p: p.stat().st_mtime)

    stage1 = _load_json(a4_scan / "stage1_result.json")
    if stage1.get("has_audio") is False or stage1.get("applicable") is False:
        na = schemas.not_applicable_result(AGENT_ID, stage1.get("reason") or "no_audio_track")
        na["raw_output_path"] = str(a4_scan / "stage1_result.json")
        na["processing_time"] = time.time() - start
        return na

    s3 = _run_stage(_WHISPER_PY, "stage3_audio_analysis.py", ["--scan-dir", str(a4_scan)],
                    logs, "stage3", _bounded_timeout("stage3", 45, remaining()))
    if not s3.get("ok"):
        stage_warnings.append("Agent 4 audio analysis stage reported an issue; partial fallback may be used.")

    s4 = _run_stage(_WHISPER_PY, "stage4_faster_whisper_transcribe.py",
                    ["--scan-dir", str(a4_scan), "--model", "tiny", "--device", "cpu", "--compute-type", "int8"],
                    logs, "stage4", _bounded_timeout("stage4", 90, remaining()))
    if not s4.get("ok"):
        stage_warnings.append("Agent 4 Whisper transcription unavailable; audio-activity fallback may be used.")

    s2 = _run_stage(_CV_PY, "stage2_mouth_extract.py", ["--scan-dir", str(a4_scan)],
                    logs, "stage2", _bounded_timeout("stage2", 75, remaining()))
    if not s2.get("ok"):
        stage_warnings.append("Agent 4 MediaPipe mouth extraction unavailable; OpenCV fallback may be used.")

    created_mouth, mouth_msg = _ensure_mouth_analysis_fallback(a4_scan, logs)
    if created_mouth:
        fallback_used = True
        stage_warnings.append(mouth_msg)
    created_tx, tx_msg = _ensure_transcription_fallback(a4_scan, logs)
    if created_tx:
        fallback_used = True
        stage_warnings.append(tx_msg)

    s5 = _run_stage(_CV_PY, "stage5_av_sync_compare.py", ["--scan-dir", str(a4_scan)],
                    logs, "stage5", _bounded_timeout("stage5", 75, remaining()))
    if not s5.get("ok"):
        stage_warnings.append("Agent 4 sync comparison stage did not complete cleanly.")

    s6 = _run_stage(_CV_PY, "stage6_avsync_agent.py", ["--scan-dir", str(a4_scan)],
                    logs, "stage6", _bounded_timeout("stage6", 30, remaining()))
    if not s6.get("ok"):
        stage_warnings.append("Agent 4 final wrapper did not complete cleanly.")

    final_path = a4_scan / "avsync_agent_result.json"
    raw = _load_json(final_path)
    if raw.get("status") == "success" and raw.get("fusion_ready") is True:
        return _map_final(raw, final_path, start, "fallback" if fallback_used else "real", stage_warnings)

    # If stage6 rejected missing wrappers but stage5 succeeded, map stage5 directly.
    stage5_path = a4_scan / "av_sync_result.json"
    stage5_raw = _load_json(stage5_path)
    if stage5_raw.get("status") == "success" and stage5_raw.get("applicable") is True:
        ev = stage5_raw.get("evidence", {}) or {}
        mapped_raw = {
            "score": stage5_raw.get("score"),
            "verdict": stage5_raw.get("verdict"),
            "confidence": stage5_raw.get("confidence"),
            "evidence": {
                "sync_error_seconds": abs(_safe_float(ev.get("estimated_offset_seconds"), 0.0) or 0.0),
                "estimated_offset_seconds": ev.get("estimated_offset_seconds"),
                "timeline_correlation_score": ev.get("timeline_correlation_score"),
                "word_count_analyzed": ev.get("word_count_analyzed"),
                "mouth_samples_analyzed": ev.get("mouth_samples_analyzed"),
                "mismatch_word_count": ev.get("mismatch_word_count"),
                "weak_match_word_count": ev.get("weak_match_word_count"),
                "mismatch_ratio": ev.get("mismatch_ratio"),
                "weak_match_ratio": ev.get("weak_match_ratio"),
                "face_detection_rate": ev.get("face_detection_rate"),
                "audio_active_ratio": ev.get("audio_active_ratio"),
                "audio_splice_score": ev.get("audio_splice_score"),
                "language_detected": ev.get("language"),
                "language_probability": ev.get("language_probability"),
                "method": ev.get("final_score_method") or "stage5_direct_mapping",
                "stage5_evidence": ev,
            },
        }
        return _map_final(mapped_raw, stage5_path, start, "fallback" if fallback_used else "real", stage_warnings)

    reason = raw.get("reason") or stage5_raw.get("reason") or raw.get("error") or stage5_raw.get("error") or "agent4_incomplete_outputs"
    return _completed_low_confidence(str(reason), a4_scan, start, stage_warnings)
