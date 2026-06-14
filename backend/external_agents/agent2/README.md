# DeepTrace AI — Agent 2: Lighting & Physics Inspector V2

A standalone, VS Code-ready implementation of **Agent 2** for DeepTrace AI.

This version is built as a modern, compression-aware forensic inspector. It does **not** rely on a single old FFT score. Instead it combines:

1. **NPR-inspired neighboring pixel residual analysis** for local synthesis artifacts.
2. **FFT spectral analysis** for unnatural frequency distributions and periodic patterns.
3. **DCT block/high-frequency analysis** for compression and synthesis irregularities.
4. **Wavelet multi-scale texture analysis** for local detail irregularities.
5. **Lighting consistency analysis** between face region and surrounding scene.
6. **Compression-aware fusion** so fragile frequency cues are down-weighted on heavily compressed social-media media.

> Important: This standalone package is designed to work immediately without downloading heavy model weights. It includes an optional adapter placeholder for integrating a pretrained NPR/ForensicsAdapter model later. The built-in detector is strong, explainable, and modern compared with naive FFT-only detectors, but you should not claim benchmark superiority until you test it on a labeled dataset.

---

## Project structure

```text
deeptrace_agent2_lighting_physics/
├── app.py                         # FastAPI server
├── run_cli.py                     # Command-line runner
├── requirements.txt               # Full dependencies
├── requirements-lite.txt          # Minimal dependencies
├── src/agent2/
│   ├── agent.py                   # Main Agent2LightingPhysics class
│   ├── preprocessing.py           # Image/video loading and frame sampling
│   ├── local_artifacts.py         # NPR-inspired neighboring residual detector
│   ├── spectral.py                # FFT + DCT analysis
│   ├── wavelet_features.py        # Wavelet analysis with fallback
│   ├── lighting.py                # Face/scene lighting consistency
│   ├── compression.py             # Compression/quality estimation
│   ├── heatmap.py                 # Evidence heatmap generation
│   ├── fusion.py                  # Compression-aware scoring
│   ├── schemas.py                 # Pydantic response schemas
│   └── utils.py                   # Utilities
├── tests/test_agent2_smoke.py     # Smoke test
└── samples/README.md              # Put test images/videos here
```

---

## What Agent 2 returns

Each analysis returns a JSON object like:

```json
{
  "agent_name": "lighting_physics",
  "version": "2.0.0",
  "score": 0.73,
  "verdict": "SUSPICIOUS",
  "confidence": 0.79,
  "uncertainty": 0.18,
  "applicable": true,
  "evidence": {
    "local_npr_score": 0.82,
    "fft_anomaly_score": 0.64,
    "dct_artifact_score": 0.70,
    "wavelet_irregularity": 0.76,
    "illumination_inconsistency": 0.58,
    "compression_level": 0.39,
    "reliability": "medium",
    "dominant_artifacts": ["neighboring-pixel residual anomalies", "wavelet texture irregularity"]
  },
  "artifacts": {
    "heatmap_path": "outputs/example/agent2_heatmap.png",
    "overlay_path": "outputs/example/agent2_overlay.png",
    "fft_spectrum_path": "outputs/example/fft_spectrum.png"
  }
}
```

---

## Setup in VS Code on Windows

### 1. Extract the ZIP

Extract the ZIP anywhere, for example:

```text
D:\DeepTrace AI\Agent 2\deeptrace_agent2_lighting_physics
```

Open this folder in VS Code.

### 2. Install Python 3.11

Use Python **3.11** if possible.

Check:

```powershell
py --version
py -0
```

### 3. Create virtual environment

In VS Code terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
```

If `py -3.11` is not found, install Python 3.11, then reopen VS Code.

### 4. Upgrade pip

```powershell
python -m pip install --upgrade pip setuptools wheel
```

### 5. Install dependencies

Recommended full install:

```powershell
pip install -r requirements.txt
```

If your laptop is slow or an install fails, use the lite version first:

```powershell
pip install -r requirements-lite.txt
```

The lite version skips FastAPI server extras and optional packages, but the CLI detector still works.

---

## Run from command line

Put an image or video inside `samples/`, then run:

```powershell
python run_cli.py --input samples\your_image.jpg --output outputs\test1
```

For video:

```powershell
python run_cli.py --input samples\your_video.mp4 --output outputs\video_test --max-frames 12
```

The result will be saved as:

```text
outputs/test1/result.json
outputs/test1/agent2_heatmap.png
outputs/test1/agent2_overlay.png
outputs/test1/fft_spectrum.png
```

---

## Run FastAPI server

```powershell
uvicorn app:app --reload --port 8002
```

Open:

```text
http://127.0.0.1:8002/docs
```

Use the `/analyze-agent2` endpoint and upload an image/video.

Health check:

```text
http://127.0.0.1:8002/health
```

---

## Test the installation

```powershell
pytest -q
```

Or run the built-in smoke test manually:

```powershell
python tests\test_agent2_smoke.py
```

---

## How to interpret the result

- `score` close to **0.0** = low suspicion from Agent 2.
- `score` close to **1.0** = high suspicion from lighting/physics/spectral evidence.
- `verdict` is Agent 2's local verdict only, not the final DeepTrace verdict.
- `confidence` is the reliability of this agent's finding after considering compression, blur, and score agreement.
- `uncertainty` rises when sub-signals disagree or the media is low-quality/compressed.

Recommended integration rule for the full DeepTrace fusion engine:

```text
Agent 2 score should be one evidence signal, not the whole final verdict.
For heavily compressed media, trust Agent 2 less and rely more on semantic/context/audio-temporal agents.
```

---

## What makes this better than a conventional Agent 2

Conventional version:

```text
FFT + wavelet heuristic → one score
```

This version:

```text
local neighboring-pixel artifacts
+ FFT spectral evidence
+ DCT artifact structure
+ wavelet texture irregularity
+ lighting consistency
+ compression-aware calibration
+ visual evidence heatmaps
```

This is much more defensible in front of judges because it gives both a score and evidence.

---

## Next upgrade after this standalone version

After this works, the next best upgrade is to plug in a real pretrained detector:

1. NPR-DeepfakeDetection pretrained model.
2. ForensicsAdapter / CLIP-based face forgery adapter.
3. Diffusion-specific reconstruction-error detector.

This package already separates the scoring logic so you can replace `local_artifacts.py` with a pretrained model later without rewriting the API.
