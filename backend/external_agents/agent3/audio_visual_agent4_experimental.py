"""
DeepTrace AI — Agent 4 Experimental Audio-Visual Sync Inspector
===============================================================

This is included because the requested stack contains WhisperX and Wav2Lip.
It should be integrated as Agent 4, not Agent 3.

Implemented here:
- WhisperX transcription/word timing when installed.
- Librosa audio energy / onset analysis.
- MediaPipe lip aperture timeline.
- Wav2Lip integration hook: supports an external Wav2Lip repository/checkpoint,
  but model files are not bundled because they are large third-party assets.

This file is not required for Agent 3 temporal stability.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


@dataclass
class AudioVisualConfig:
    max_frames: int = 30
    wav2lip_repo: Optional[str] = None
    wav2lip_checkpoint: Optional[str] = None
    whisperx_model: str = "base"
    device: str = "cpu"


class AudioVisualSyncExperimentalAgent:
    def __init__(self, config: Optional[AudioVisualConfig] = None) -> None:
        self.config = config or AudioVisualConfig()

    def analyze(self, video_path: Union[str, Path]) -> Dict[str, Any]:
        start = time.time()
        path = Path(video_path)
        if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
            return self._result(0.0, {"reason": "not_video"}, start, applicable=False)

        audio_path = self._extract_audio(path)
        if not audio_path:
            return self._result(0.0, {"reason": "no_audio_or_ffmpeg_failed"}, start, applicable=False)

        lip_score, lip_info = self._lip_motion_score(path)
        audio_score, audio_info = self._audio_energy_score(audio_path)
        whisper_info = self._whisperx_info(audio_path)
        wav2lip_info = self._wav2lip_hook(path, audio_path)

        parts = [x for x in [lip_score, audio_score] if x is not None]
        score = float(np.mean(parts)) if parts else 0.0
        evidence = {
            "lip_motion_score": lip_score,
            "audio_splice_energy_score": audio_score,
            "lip_motion": lip_info,
            "audio_energy": audio_info,
            "whisperx": whisper_info,
            "wav2lip": wav2lip_info,
            "note": "This is Agent 4 experimental. Keep it separate from Agent 3 temporal stability.",
        }
        return self._result(score, evidence, start, applicable=True)

    def _result(self, score: float, evidence: Dict[str, Any], start: float, applicable: bool = True) -> Dict[str, Any]:
        return {
            "agent_name": "audio_visual_sync_experimental",
            "score": round(float(score), 4),
            "evidence": evidence,
            "processing_time": round(time.time() - start, 3),
            "applicable": applicable,
            "error": None,
        }

    def _extract_audio(self, path: Path) -> Optional[Path]:
        out = Path(tempfile.gettempdir()) / f"deeptrace_audio_{path.stem}.wav"
        cmd = ["ffmpeg", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(out)]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return out if out.exists() and out.stat().st_size > 0 else None
        except Exception:
            return None

    def _audio_energy_score(self, audio_path: Path) -> Tuple[Optional[float], Dict[str, Any]]:
        try:
            import librosa  # type: ignore
        except Exception as exc:
            return None, {"available": False, "reason": f"librosa_import_failed: {exc}"}
        try:
            y, sr = librosa.load(str(audio_path), sr=16000)
            onset = librosa.onset.onset_strength(y=y, sr=sr)
            if len(onset) < 3:
                return 0.0, {"available": True, "reason": "short_audio"}
            diff = np.diff(onset)
            spike = float(np.max(np.abs(diff)) / (np.std(diff) * 8 + 1e-6))
            score = float(np.clip(spike, 0.0, 1.0))
            return score, {"available": True, "score": round(score, 4), "duration": round(len(y) / sr, 3)}
        except Exception as exc:
            return None, {"available": False, "reason": f"audio_energy_failed: {exc}"}

    def _lip_motion_score(self, video_path: Path) -> Tuple[Optional[float], Dict[str, Any]]:
        try:
            import mediapipe as mp  # type: ignore
        except Exception as exc:
            return None, {"available": False, "reason": f"mediapipe_import_failed: {exc}"}
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return None, {"available": False, "reason": "video_open_failed"}
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idxs = np.linspace(0, max(total - 1, 1), min(self.config.max_frames, max(total, 1))).astype(int)
            face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
            apertures: List[float] = []
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if not res.multi_face_landmarks:
                    continue
                lm = res.multi_face_landmarks[0].landmark
                face_h = abs(lm[10].y - lm[152].y) + 1e-6
                aperture = abs(lm[14].y - lm[13].y) / face_h
                apertures.append(float(aperture))
            if len(apertures) < 3:
                return None, {"available": True, "reason": "not_enough_lip_frames"}
            motion = np.abs(np.diff(apertures))
            score = float(np.clip(np.std(motion) / (np.mean(motion) + 1e-6), 0, 1))
            return score, {"available": True, "score": round(score, 4), "frames_used": len(apertures)}
        except Exception as exc:
            return None, {"available": False, "reason": f"lip_motion_failed: {exc}"}
        finally:
            cap.release()

    def _whisperx_info(self, audio_path: Path) -> Dict[str, Any]:
        try:
            import whisperx  # type: ignore
        except Exception as exc:
            return {"available": False, "reason": f"whisperx_not_installed_or_failed: {exc}"}
        try:
            model = whisperx.load_model(self.config.whisperx_model, self.config.device)
            result = model.transcribe(str(audio_path), batch_size=8)
            words = []
            for seg in result.get("segments", [])[:5]:
                words.append({"text": seg.get("text", ""), "start": seg.get("start"), "end": seg.get("end")})
            return {"available": True, "language": result.get("language"), "sample_segments": words}
        except Exception as exc:
            return {"available": False, "reason": f"whisperx_runtime_failed: {exc}"}

    def _wav2lip_hook(self, video_path: Path, audio_path: Path) -> Dict[str, Any]:
        if not self.config.wav2lip_repo or not self.config.wav2lip_checkpoint:
            return {
                "available": False,
                "reason": "Wav2Lip requires external repo path and checkpoint. Not bundled in ZIP.",
                "expected": "git clone https://github.com/Rudrabha/Wav2Lip external/Wav2Lip and provide wav2lip_gan.pth checkpoint",
            }
        repo = Path(self.config.wav2lip_repo)
        checkpoint = Path(self.config.wav2lip_checkpoint)
        if not repo.exists() or not checkpoint.exists():
            return {"available": False, "reason": "Wav2Lip repo/checkpoint path does not exist"}
        return {
            "available": True,
            "reason": "Wav2Lip hook configured. Implement SyncNet confidence extraction or run Wav2Lip inference script as team Agent 4 task.",
            "repo": str(repo),
            "checkpoint": str(checkpoint),
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--wav2lip-repo", default=None)
    parser.add_argument("--wav2lip-checkpoint", default=None)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    cfg = AudioVisualConfig(wav2lip_repo=args.wav2lip_repo, wav2lip_checkpoint=args.wav2lip_checkpoint)
    res = AudioVisualSyncExperimentalAgent(cfg).analyze(args.file)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.save:
        Path("outputs").mkdir(exist_ok=True)
        out = Path("outputs") / f"{Path(args.file).stem}_agent4_audio_visual_experimental.json"
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved to: {out}")
