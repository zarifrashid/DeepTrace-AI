"""
Agent 4 adapter — Audio-Visual Sync Inspector (Neloy).

Agent 4 is a 6-stage pipeline with conflicting heavy deps (faster-whisper vs
opencv/mediapipe) that originally required TWO separate virtualenvs. We never
import it in-process; we drive its CLI stages through subprocess so a broken
dependency can only fail this one agent, never the FastAPI server.

Python executables are configurable via env vars so you can point the whisper
stages and the cv stages at different venvs:

    DEEPTRACE_A4_WHISPER_PY   (default: current interpreter)
    DEEPTRACE_A4_CV_PY        (default: current interpreter)

If audio is absent or the media is an image, we short-circuit to
NOT_APPLICABLE without spawning anything.

Reliability patch:
When a video has audio but one of Agent 4's heavy stages is unavailable, the
adapter now returns a completed, low-confidence FALLBACK token instead of
masking the whole audio-visual modality as NOT_APPLICABLE. This keeps all five
forensic tokens visible to Cross-Attention without inventing evidence.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from deeptrace_core import schemas
from .base import AGENT_DIRS, TIMEOUTS

AGENT_ID = "agent_4"
_DIR = AGENT_DIRS[AGENT_ID]
_SRC = _DIR / "src"
_TIMEOUT = TIMEOUTS[AGENT_ID]

_WHISPER_PY = os.environ.get("DEEPTRACE_A4_WHISPER_PY", sys.executable)
_CV_PY = os.environ.get("DEEPTRACE_A4_CV_PY", sys.executable)


def _run_stage(py: str, script: str, args: List[str], log_dir: Path,
               name: str, timeout: int) -> Dict[str, Any]:
    cmd = [py, str(_SRC / script), *args]
    log_file = log_dir / f"agent4_{name}.log"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, cwd=str(_DIR))
        log_file.write_text(
            f"$ {' '.join(cmd)}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}",
            encoding="utf-8", errors="replace",
        )
        return {"ok": proc.returncode == 0, "returncode": proc.returncode, "log": str(log_file)}
    except subprocess.TimeoutExpired:
        log_file.write_text(f"$ {' '.join(cmd)}\n\nTIMEOUT after {timeout}s", encoding="utf-8")
        return {"ok": False, "timeout": True, "log": str(log_file)}
    except Exception as exc:
        log_file.write_text(f"$ {' '.join(cmd)}\n\nERROR: {exc}", encoding="utf-8")
        return {"ok": False, "error": str(exc), "log": str(log_file)}


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _stage_file_status(scan_dir: Path) -> Dict[str, bool]:
    return {
        "audio_analysis.json": (scan_dir / "audio_analysis.json").exists(),
        "mouth_analysis.json": (scan_dir / "mouth_analysis.json").exists(),
        "transcription.json": (scan_dir / "transcription.json").exists(),
        "av_sync_result.json": (scan_dir / "av_sync_result.json").exists(),
        "avsync_agent_result.json": (scan_dir / "avsync_agent_result.json").exists(),
    }


def _limited_fallback_result(
    reason: str,
    start: float,
    final_path: Optional[Path] = None,
    scan_dir: Optional[Path] = None,
    stage_statuses: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Return a neutral/low-confidence completed token for Cross-Attention.

    This is intentionally NOT a fake detector result. It tells fusion:
    "the AV-sync agent was invoked for a video-with-audio, but real AV evidence
    was unavailable because a stage/dependency failed; treat this modality as
    weak, near-neutral fallback evidence instead of removing it silently."
    """
    scan_dir = scan_dir or (final_path.parent if final_path else None)
    audio = _read_json(scan_dir / "audio_analysis.json") if scan_dir else {}
    av_sync = _read_json(scan_dir / "av_sync_result.json") if scan_dir else {}
    transcription = _read_json(scan_dir / "transcription.json") if scan_dir else {}
    mouth = _read_json(scan_dir / "mouth_analysis.json") if scan_dir else {}

    evidence = {
        "sync_error_seconds": None,
        "phoneme_alignment_score": None,
        "audio_splicing_detected": False,
        "transcript_available": bool(transcription.get("segments") or transcription.get("text")),
        "word_count_analyzed": 0,
        "mouth_samples_analyzed": 0,
        "audio_active_ratio": audio.get("audio_active_ratio"),
        "audio_duration_seconds": audio.get("audio_duration_seconds"),
        "audio_quality": audio.get("audio_quality"),
        "fallback_reason": reason,
        "method": "agent4_limited_fallback_no_claim",
        "required_outputs_present": _stage_file_status(scan_dir) if scan_dir else {},
        "stage_statuses": stage_statuses or {},
        "native_av_sync_status": av_sync.get("status"),
        "native_av_sync_reason": av_sync.get("reason"),
        "mouth_summary_available": bool(mouth.get("summary")),
        "limitations": [
            "Agent 4 was executed for a video with audio, but one or more heavy AV-sync stages did not produce required outputs.",
            "This fallback token is neutral and low-confidence; it prevents Cross-Attention from overclaiming or silently dropping the audio-visual modality.",
            "Install Agent 4 dependencies and FFmpeg for real lip-sync mismatch scoring.",
        ],
    }
    warnings = [
        f"agent4_limited_fallback: {reason}",
        "real Agent 4 AV-sync evidence unavailable; neutral fallback token used",
    ]
    warnings.extend(extra_warnings or [])

    candidate = {
        "agent_id": AGENT_ID,
        "score": 0.5,
        "verdict": "UNCERTAIN",
        "confidence": 0.15,
        "uncertainty": 0.90,
        "applicable": True,
        "usable_for_fusion": True,
        "status": "completed",
        "model_backend": "fallback",
        "evidence": evidence,
        "timeline": [],
        "warnings": warnings,
        "raw_output_path": str(final_path) if final_path else None,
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

    stage_statuses: Dict[str, Dict[str, Any]] = {}

    # Stage 1: preprocess -> creates work_root/scan_xxx/
    stage_statuses["stage1_preprocess"] = _run_stage(
        _CV_PY, "stage1_preprocess.py",
        ["--input", str(file_path), "--output", str(work_root)],
        logs, "stage1", remaining()
    )
    scan_dirs = [p for p in work_root.glob("scan_*") if p.is_dir()]
    if not scan_dirs:
        return schemas.failed_result(
            AGENT_ID, "agent4_stage1_failed (no scan dir produced)", time.time() - start,
            warnings=["check outputs logs for ffmpeg/preprocess errors"])
    a4_scan = max(scan_dirs, key=lambda p: p.stat().st_mtime)

    # Stage 3 + 4 (audio + whisper) — whisper venv
    stage_statuses["stage3_audio_analysis"] = _run_stage(
        _WHISPER_PY, "stage3_audio_analysis.py", ["--scan-dir", str(a4_scan)],
        logs, "stage3", remaining())
    stage_statuses["stage4_transcribe"] = _run_stage(
        _WHISPER_PY, "stage4_faster_whisper_transcribe.py",
        ["--scan-dir", str(a4_scan), "--model", "tiny", "--device", "cpu", "--compute-type", "int8"],
        logs, "stage4", remaining())
    # Stage 2 + 5 (mouth + sync compare) — cv venv
    stage_statuses["stage2_mouth_extract"] = _run_stage(
        _CV_PY, "stage2_mouth_extract.py", ["--scan-dir", str(a4_scan)],
        logs, "stage2", remaining())
    stage_statuses["stage5_sync_compare"] = _run_stage(
        _CV_PY, "stage5_av_sync_compare.py", ["--scan-dir", str(a4_scan)],
        logs, "stage5", remaining())
    # Stage 6 — final wrapper
    stage_statuses["stage6_wrapper"] = _run_stage(
        _CV_PY, "stage6_avsync_agent.py", ["--scan-dir", str(a4_scan)],
        logs, "stage6", remaining())

    final_path = a4_scan / "avsync_agent_result.json"
    if not final_path.exists():
        return _limited_fallback_result(
            "agent4_no_final_output_stage6_missing",
            start,
            final_path=final_path,
            scan_dir=a4_scan,
            stage_statuses=stage_statuses,
            extra_warnings=["stage6 did not produce avsync_agent_result.json"],
        )

    try:
        raw = json.loads(final_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _limited_fallback_result(
            f"agent4_bad_json: {exc}",
            start,
            final_path=final_path,
            scan_dir=a4_scan,
            stage_statuses=stage_statuses,
        )

    status = str(raw.get("status") or "").lower()
    applicable = bool(raw.get("applicable", True))

    # Map Agent 4 native states to DeepTrace.
    if status in ("not_applicable", "not_ready") or not applicable:
        reason = raw.get("reason") or "no_speech_detected"
        error_text = str(raw.get("error") or "")
        # A real no-audio/no-speech case is logically not applicable. But a video
        # with audio that merely lacks stage outputs should stay as a weak token.
        if reason == "missing_required_outputs" or "Missing files" in error_text:
            return _limited_fallback_result(
                reason,
                start,
                final_path=final_path,
                scan_dir=a4_scan,
                stage_statuses=stage_statuses,
                extra_warnings=[error_text] if error_text else [],
            )
        na = schemas.not_applicable_result(AGENT_ID, reason)
        na["raw_output_path"] = str(final_path)
        na["processing_time"] = time.time() - start
        return na
    if status == "failed":
        return _limited_fallback_result(
            raw.get("error") or "agent4_failed",
            start,
            final_path=final_path,
            scan_dir=a4_scan,
            stage_statuses=stage_statuses,
        )

    score = raw.get("score", 0.0)
    confidence = raw.get("confidence", 0.0)
    evidence = raw.get("evidence", {}) or {}
    sync_error = evidence.get("sync_error_seconds")
    uncertainty = 1.0 - abs(float(score or 0.0) - 0.5) * 2.0

    candidate = {
        "agent_id": AGENT_ID,
        "score": score,
        "verdict": raw.get("verdict"),
        "confidence": confidence,
        "uncertainty": uncertainty,
        "applicable": True,
        "status": "completed",
        "model_backend": "real",
        "evidence": evidence,
        "timeline": evidence.get("sync_timeline", []) if isinstance(evidence.get("sync_timeline"), list) else [],
        "warnings": [],
        "raw_output_path": str(final_path),
        "processing_time": time.time() - start,
        "error": None,
    }
    return schemas.normalize(AGENT_ID, candidate)
