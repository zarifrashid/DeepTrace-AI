# DeepTrace AV Sync Agent — Run Guide

This package excludes `.venv` and `.venv311` because virtual environments are too large.
Create environments locally after unzipping.

## Recommended setup

Use two Python 3.11 environments because MediaPipe and Whisper/Faster-Whisper can pull conflicting `protobuf` / `numpy` versions.

### Environment A — Stage 1, 2, 3

```cmd
cd E:\University\Project\deeptrace-avsync-agent
py -3.11 -m venv .venv311_cv
.venv311_cv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements-cv.txt
```

Run:

```cmd
python src\stage1_preprocess.py --input samples\real_face_talking.mp4
python src\stage2_mouth_extract.py --scan-dir outputs\scan_8cf48d7b6431
python src\stage3_audio_analysis.py --scan-dir outputs\scan_8cf48d7b6431
```

### Environment B — Stage 4

```cmd
cd E:\University\Project\deeptrace-avsync-agent
py -3.11 -m venv .venv311_whisper
.venv311_whisper\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements-whisper.txt
```

Run either command below. Both now work:

```cmd
python src\stage4_faster_whisper_transcribe.py --scan-dir outputs\scan_8cf48d7b6431 --model tiny --device cpu --compute-type int8
```

or the compatibility command:

```cmd
python src\stage4_whisperx_transcribe.py --scan-dir outputs\scan_8cf48d7b6431 --model tiny --device cpu --compute-type int8
```

## Notes

- `test_no_audio.mp4` is for no-audio handling.
- `test_with_audio.mp4` has a generated beep tone, not real speech.
- `real_face_talking.mp4` is the real validation file for mouth + audio + transcription.
- `bad_file.txt` is for unsupported-file handling.

## Fixed in this package

- Added missing `src/stage4_faster_whisper_transcribe.py`.
- Kept `src/stage4_whisperx_transcribe.py` working as a compatibility wrapper.
- Fixed Stage 3 splice scoring so 0 valid onset spikes gives `splice_score = 0.0`.
- Added separated requirements files to avoid package conflicts.
