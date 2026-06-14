# DeepTrace AI — Agent 3: Temporal Consistency Inspector

This is your standalone **Agent 3** package for DeepTrace AI.

It detects temporal instability in videos using a real lightweight forensic pipeline:

- OpenCV dense optical flow
- face-boundary motion inconsistency
- frame-to-frame flicker scoring
- SSIM structural change
- Laplacian sharpness inconsistency
- suspicious frame/timestamp extraction

It does **not** need GPU, TimeSformer download, or any huge model file. This makes it safer for local VS Code testing and hackathon deployment.

---

## 1. What this agent returns

Output is compatible with the DeepTrace fusion engine:

```json
{
  "agent_name": "temporal_stability",
  "score": 0.74,
  "evidence": {
    "optical_flow_anomaly": 0.69,
    "flickering_score": 0.81,
    "sharpness_inconsistency": 0.62,
    "suspicious_frames": [5, 9, 14],
    "suspicious_timestamps": [1.2, 3.7, 8.1],
    "frame_count_analyzed": 30,
    "image_mode": false
  },
  "processing_time": 2.4,
  "applicable": true,
  "error": null
}
```

Score meaning:

- `0.00–0.39` = low temporal suspicion
- `0.40–0.64` = moderate temporal suspicion
- `0.65–1.00` = high temporal suspicion

Important: Agent 3 does not detect every possible deepfake by itself. It detects temporal instability. The full DeepTrace verdict must combine this with the other four agents.

---

## 2. Run in VS Code — Windows

Open the folder in VS Code, then run:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install --prefer-binary -r requirements.txt
```


## Windows install error fix

If installation fails on `numpy==1.26.4` with an error like `Unknown compiler(s)` or `No module named cv2`, it means dependencies did not install. Most often your Python is newer than the pinned NumPy/OpenCV wheels.

Recommended fix:

```bash
python --version
python -m pip install --upgrade pip setuptools wheel
pip install --prefer-binary -r requirements.txt
```

Or run:

```bash
setup_windows.bat
```

If it still fails, install Python 3.11 or 3.12 from python.org, then recreate the virtual environment:

```bash
deactivate
rmdir /s /q .venv
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install --prefer-binary -r requirements.txt
```

Then test:

```bash
python cli.py --file samples/flicker_manipulated_like.mp4 --save
```

Generate two test videos:

```bash
python scripts/generate_test_videos.py
```

Test the smooth/real-like video:

```bash
python cli.py --file samples/smooth_real_like.mp4 --save
```

Test the manipulated/flicker-like video:

```bash
python cli.py --file samples/flicker_manipulated_like.mp4 --save
```

Then test your own files:

```bash
python cli.py --file "C:\Users\YourName\Downloads\test_video.mp4" --save
```

---

## 3. Run as API server

```bash
uvicorn app:app --reload --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

Use the `/analyze-temporal` endpoint and upload a video.

---

## 4. How to integrate into DeepTrace backend

Copy `temporal_agent.py` into your backend, for example:

```text
backend/agents/temporal_agent.py
```

Then call it like this:

```python
from agents.temporal_agent import TemporalConsistencyAgent

agent = TemporalConsistencyAgent()
result = agent.analyze("/path/to/uploaded/video.mp4")
```

If your DeepTrace preprocessor already extracts frames:

```python
result = agent.analyze_frames(
    frames=preprocessed_data["frames"],
    fps=preprocessed_data.get("fps", 25.0),
    duration=preprocessed_data.get("duration"),
    source_name=scan_id,
)
```

Put `result` into your main `agent_results` dictionary under `temporal_stability`.

---

## 5. What to tell judges

Say this:

> I built Agent 3, the Temporal Consistency Inspector. Deepfakes can look realistic in a single frame, but they often fail over time. My agent extracts frames, detects the face region, measures optical-flow instability around the face boundary, computes frame-to-frame flicker using SSIM and histogram shifts, checks sharpness mismatch using Laplacian variance, and returns suspicious timestamps to the fusion engine.

Also say:

> For the BuildFest MVP, we implemented the lightweight OpenCV temporal detector because it runs fast without GPU. The architecture is ready to upgrade to TimeSformer/VideoMAE for heavier temporal transformer analysis after the event.

Do **not** claim this agent alone detects all deepfakes.

---

## 6. Files

```text
deeptrace_agent3_temporal/
├── temporal_agent.py          # Main Agent 3 implementation
├── cli.py                     # Command-line tester
├── app.py                     # FastAPI test server
├── integration_example.py     # How to plug into full backend
├── requirements.txt
├── scripts/
│   └── generate_test_videos.py
├── samples/
│   └── README.md
├── outputs/
└── tests/
    └── test_temporal_agent.py
```

---

## 7. Practical limitation

This is a real temporal-forensic MVP, not a fully trained benchmarked research model. Some high-quality deepfakes may be temporally stable and may not be caught by this agent alone. That is why DeepTrace uses 5 agents and a fusion engine.

---

# Full-stack research version

For the version with MediaPipe + PyTorch + Transformers + VideoMAE/TimeSformer, read:

```text
README_FULLSTACK.md
```

Quick run:

```bat
pip install --prefer-binary -r requirements-fullstack.txt
python cli_fullstack.py --file samples\flicker_manipulated_like.mp4 --save
```
