# DeepTrace Agent 1 — Facial Identity & Geometry Inspector V2.1

Standalone module for **DeepTrace AI Agent 1**. This agent analyzes facial authenticity evidence from images or sampled video frames.

It is designed as a modern, evidence-producing forensic agent rather than a simple landmark-ratio detector. Version 2.1 includes the review-based upgrade: optional real InsightFace/SCRFD face detection and ArcFace identity embeddings for video identity drift, with safe OpenCV/MediaPipe fallback when those models are unavailable.

## What it checks

- Face detection and face quality
- Optional InsightFace SCRFD detection + ArcFace identity embeddings when `requirements.txt` is installed
- Facial geometry consistency
- Landmark/mesh-based evidence when MediaPipe is installed
- Face boundary blending/seam artifacts
- Inner-face vs outer-face coherence
- Local facial texture/residual artifact score
- Identity drift across video frames using ArcFace embeddings when available, otherwise color/texture fallback descriptors
- Temporal landmark/face-box instability across video frames
- Conservative uncertainty and reliability labels
- Visual artifacts: face crop, landmark overlay, boundary heatmap, debug overlay

## Important honesty note

This standalone package includes a strong **local artifact + identity/geometry forensic MVP** and optional real InsightFace/ArcFace support.
It does **not** ship pretrained ForensicsAdapter/LN-CLIP-DF weights because those models must be downloaded separately from their official repositories.
For the BuildFest MVP, this agent is suitable as Agent 1 evidence inside the 5-agent DeepTrace fusion system.
Do not present Agent 1 alone as the full final deepfake verdict.

## Folder structure

```text
deeptrace_agent1_facial_geometry/
├── app.py                       # FastAPI server
├── run_cli.py                   # command-line runner
├── requirements.txt             # full dependencies
├── requirements-lite.txt        # safer install if MediaPipe/InsightFace causes issues
├── src/agent1/
│   ├── analyzer.py              # main Agent 1 pipeline
│   ├── face.py                  # face detection + landmarks
│   ├── features.py              # geometry, texture, boundary, identity features
│   ├── fusion.py                # scoring, uncertainty, verdict
│   ├── schemas.py               # dataclasses / result formatting
│   ├── utils.py                 # helpers
│   └── visuals.py               # overlays and heatmaps
├── samples/
│   └── sample_face_like.jpg
└── tests/
    └── test_smoke.py
```

## Quick start on Windows / VS Code

Open this folder in VS Code, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements-lite.txt
```

If you want the optional stronger landmark stack, try:

```powershell
pip install -r requirements.txt
```

If MediaPipe or InsightFace fails on your system, use `requirements-lite.txt`. The agent will still run with OpenCV-based fallback logic. For the strongest identity-drift evidence, install `requirements.txt` so `real_identity_embedding_available` can become `true` in `result.json`.

## Run command-line test

```powershell
python run_cli.py --input samples\sample_face_like.jpg --output outputs\sample_test
```

Then open:

```text
outputs\sample_test\result.json
outputs\sample_test\agent1_face_crop.png
outputs\sample_test\agent1_landmark_overlay.png
outputs\sample_test\agent1_boundary_heatmap.png
outputs\sample_test\agent1_debug_overlay.png
```

## Test your own image

Put your image inside `samples`, for example:

```text
samples\my_ai_face.jpg
```

Run:

```powershell
python run_cli.py --input samples\my_ai_face.jpg --output outputs\my_ai_face_test
```

## Test video

```powershell
python run_cli.py --input samples\my_video.mp4 --output outputs\video_test --max-frames 12
```

Agent 1 will sample frames and compute identity drift / temporal instability.

## Run as FastAPI server

```powershell
uvicorn app:app --reload --port 8001
```

Open:

```text
http://127.0.0.1:8001/docs
```

Upload file to:

```text
POST /analyze-agent1
```

## Run tests

```powershell
pytest -q
```

## Output verdict meaning

- `LOW_SUSPICION`: Agent 1 found weak or normal facial evidence.
- `UNCERTAIN`: Agent 1 found some suspicious evidence, but not enough to overclaim.
- `SUSPICIOUS`: Agent 1 found strong face-specific evidence.

Agent 1 is only one forensic dimension. The final DeepTrace verdict should come from multi-agent fusion.

## Recommended judge-facing explanation

> Agent 1 is not a simple landmark-ratio detector. It combines face detection, local facial artifact analysis, inner/outer face coherence, boundary blending checks, facial geometry evidence, and video identity drift. It is quality-aware and returns uncertainty when face evidence is weak or unreliable.


## Version 2.1 review-based upgrade

The previous Agent 1 review said the package was clean and explainable but did not actually use InsightFace for identity drift. This version fixes that gap:

- Adds optional InsightFace `buffalo_l` backend with SCRFD detection and ArcFace recognition embeddings.
- Uses real ArcFace embeddings for video identity drift when available.
- Falls back to the earlier color/texture descriptor when InsightFace is not installed or cannot load.
- Adds backend reporting in `evidence.backend_status`.
- Adds `real_identity_embedding_available`, `identity_embedding_frames`, `identity_embedding_sources`, and `identity_descriptor_backend` fields.
- Keeps conservative verdict logic so Agent 1 does not overclaim from facial evidence alone.

To enable the stronger backend:

```powershell
pip install -r requirements.txt
python run_cli.py --input samples\your_video.mp4 --output outputs\agent1_video --max-frames 12
```

Then check `result.json`:

```json
"real_identity_embedding_available": true,
"identity_descriptor_backend": "insightface_arcface"
```

If these remain `false`, the module still works, but it is using fallback descriptors.


## V2.4 synthetic portrait upgrade

This package includes a stronger standalone Agent 1 scoring branch for AI-style face portraits. It adds `synthetic_portrait_style_score`, based on RGB edge-channel mismatch, chromatic halo, clean centered portrait composition, smooth background, and stylized face rendering cues.

This makes Agent 1 much stronger on stylized AI portraits than the previous geometry-heavy V2.1 version.

Expected on the provided sample images:

| Sample | Expected score | Expected verdict |
|---|---:|---|
| `samples/person2_ai_generated_style.png` | ~0.70 | `SUSPICIOUS` |
| `samples/person3_real_group_photo.jpg` | ~0.09 | `LOW_SUSPICION` |

