# DeepTrace AI — Unified Forensic Agent Layer (Integration Backend)

**Explainable Multimodal Deepfake Forensics System** · *"DeepTrace doesn't detect fakes. It proves them."*

This package is the **integration bridge** that turns five independently-built
forensic agents into one production-style pipeline:

```
upload → media inspection → 5 agents (parallel, isolated) → normalized schema
       → dynamic fusion → confidence/uncertainty → EN/BN forensic report
       → artifact URLs → frontend-ready JSON
```

The five agents are preserved untouched under `external_agents/`. Nothing in
their source was rewritten — only adapter, orchestrator, fusion, explainer, and
API layers were added around them.

---

## 1. What was integrated

| Agent | Member | Layer | Entrypoint used | Runs offline? |
|---|---|---|---|---|
| Agent 1 | Talha | Facial Geometry | `agent1.analyze_file()` (import) | Yes (InsightFace/MediaPipe optional → fallback) |
| Agent 2 | Farhan | Lighting Physics | `Agent2LightingPhysics().analyze()` (import) | Yes (needs PyWavelets to score; else fails gracefully) |
| Agent 3 | Wahid | Temporal Stability | `FullStackTemporalConsistencyAgent` (import) | Fallback yes; **VideoMAE primary** needs torch/transformers + HF weights |
| Agent 4 | Neloy | Audio-Visual Sync | 6-stage CLI via **subprocess** | Needs faster-whisper + ffmpeg + mediapipe |
| Agent 5 | Zarif | Semantic Context | `agent5_adapter` (import, pushd) | Needs torch + CLIP/SigLIP/SBERT/EasyOCR |

## 2. Files added (the integration layer)

```
backend/
├── main.py                       # FastAPI app, CORS, lazy startup
├── requirements.txt
├── routers/analyze.py            # /analyze, /api/analyze, status, agents/status, artifacts
├── deeptrace_core/
│   ├── schemas.py                # normalized schema + dependency-free validator + label maps
│   ├── media_utils.py            # media-type detect, audio probe (ffprobe), OCR, upload validation
│   ├── artifact_utils.py         # scan folders, local-path→safe URL, traversal-guarded serving
│   ├── status_store.py           # in-memory per-scan progress
│   ├── fusion.py                 # dynamic weighted fusion engine
│   ├── explainer.py              # LLM hook + deterministic fallback
│   ├── report_templates.py       # EN + BN report builders
│   └── orchestrator.py           # the conductor
├── adapters/
│   ├── base.py                   # move-safe path resolution, sys.path isolation, timeouts
│   ├── agent{1..5}_adapter.py    # one adapter per agent
│   └── __init__.py               # ADAPTERS registry
├── external_agents/agent{1..5}/  # YOUR agents, preserved (pycache/heavy media trimmed)
└── scripts/test_integrated_pipeline.py
```

No agent source files, configs, model READMEs, or `knowledge_base.json` were
deleted. (To keep the download small, regeneratable `__pycache__`, `outputs/`,
and heavy `samples/*.mp4|png` were excluded — drop your originals back in if you
want the sample assets.)

## 3. Normalized schema (every adapter returns this)

```json
{
  "agent_id": "agent_1..agent_5",
  "agent_name": "...", "display_name": "...", "member": "...",
  "score": 0.0, "verdict": "AUTHENTIC|MANIPULATED|UNCERTAIN|NOT_APPLICABLE",
  "confidence": 0.0, "uncertainty": 0.0,
  "applicable": true, "usable_for_fusion": true,
  "status": "completed|failed|skipped|not_applicable",
  "skip_reason": null, "model_backend": "real|fallback|demo|unavailable",
  "evidence": {}, "artifacts": {}, "timeline": [], "warnings": [],
  "raw_output_path": null, "processing_time": 0.0, "error": null
}
```

The **canonical verdict is recomputed from the validated score** (`schemas.normalize`)
so every agent speaks one language. A safe-failed agent returning `score=0.5` is
treated as UNCERTAIN, never as real suspicion. Validation is dependency-free
(no pydantic required) so the whole layer runs anywhere; pydantic models can be
layered on top if you want them.

## 4. How each agent is normalized

- **Agent 1**: imported directly; artifacts (face crop, landmark overlay, boundary
  heatmap, debug overlay) copied to scan folder and exposed as URLs; `backend_status`
  → `model_backend` (`real` if InsightFace embeddings used, else `fallback`); no-face → NOT_APPLICABLE.
- **Agent 2**: imported; `.to_dict()` normalized; heatmap/FFT/overlay/reference-frame
  artifacts published; low reliability (compression/blur) raises a warning.
- **Agent 3**: VideoMAE primary via `FullStackTemporalConsistencyAgent`
  (`require_deep_model=False` so missing torch can't raise). If the transformer
  layer didn't contribute → `model_backend="fallback"`, `confidence×0.65`,
  `uncertainty+0.20`. Suspicious windows/frames → `timeline`.
- **Agent 4**: subprocess-only. Stage1 → finds scan dir → stages 3/4 (whisper py),
  2/5/6 (cv py) → reads `avsync_agent_result.json`. Image → NOT_APPLICABLE(`image_input`);
  no audio → NOT_APPLICABLE(`no_audio_track`); `not_ready`/no-speech → NOT_APPLICABLE;
  timeouts/crashes → failed, excluded. Logs saved to `outputs/{scan}/logs/`.
- **Agent 5**: imported with pushd into its dir so `models/knowledge_base.json`
  resolves; caption + OCR passed through; no caption/OCR → confidence reduced;
  missing heavy models → fails gracefully and is excluded.

## 5. Fusion formula

Base weights per media profile (image / video+audio / video-noaudio) →
exclude not-applicable/failed/errored/demo(non-demo) agents →
`reliability = clamp(0.15 + 0.55·conf + 0.30·(1−unc))` (×0.80 if fallback) →
`effective = base·reliability` → normalize → `raw = Σ score·w` →
`calibrated = sigmoid(2.2·(raw−0.5))`. Verdict: MANIPULATED if calibrated ≥ 0.67
(or ≥2 strong agents & ≥0.58); AUTHENTIC if ≤0.33 and no strong suspicious agent;
else UNCERTAIN. Low agreement in the mid-band is forced to UNCERTAIN. **Conservative
by design** — one weak suspicious agent never produces MANIPULATED.

## 6. LLM explanation layer

`explainer.generate_forensic_report` sends **only structured evidence** (never raw
media) to the LLM with a strict "you do not classify, you only explain" instruction.
If `OPENAI_API_KEY` is unset or the call fails, a deterministic EN+BN rule-based
report is returned. The pipeline always yields `report_en` + `report_bn`.

## 7. Artifact serving

Local artifact paths are copied into `outputs/{scan_id}/artifacts/` and returned as
`/api/artifacts/{scan_id}/{filename}`. `resolve_artifact` refuses path traversal and
only serves files physically inside that folder. Large media is never base64'd into JSON.

## 8. Error handling

Every adapter catches all exceptions and returns the normalized schema. Per-agent
timeouts (1:60s 2:60s 3:120s 4:180s 5:120s). One failed/timed-out/crashed agent is
excluded from fusion but still shown to the frontend. No stack traces reach the API.

---

## 9. How to run (Windows PowerShell / CMD)

```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

(macOS/Linux: `source .venv/bin/activate`.) Entry file is `main.py` → `uvicorn main:app`.

### Health & status
```bat
curl http://localhost:8000/api/health
curl http://localhost:8000/api/agents/status
```

### Image upload
```bat
curl -X POST http://localhost:8000/api/analyze -F "file=@C:\path\to\image.jpg"
```

### Video upload (attempts Agent 3; Agent 4 if audio present)
```bat
curl -X POST http://localhost:8000/api/analyze -F "file=@C:\path\to\video.mp4"
```

### Demo mode (clearly labeled sample case)
```bat
curl -X POST http://localhost:8000/api/analyze -F "file=@anything" -F "demo_mode=true"
```

### Run the integration test
```bat
set PYTHONPATH=.
python scripts\test_integrated_pipeline.py
```

### Agent 4 dual-venv (optional)
```bat
set DEEPTRACE_A4_WHISPER_PY=C:\path\to\whisper_venv\Scripts\python.exe
set DEEPTRACE_A4_CV_PY=C:\path\to\cv_venv\Scripts\python.exe
```

---

## 10. Which agents are fully working vs. need deps

- **Agent 1**: fully working offline (fallback face stack); add InsightFace/MediaPipe for "real".
- **Agent 2**: working; install **PyWavelets** so it scores instead of failing gracefully.
- **Agent 3**: fallback (optical-flow) works offline; install torch+transformers for **VideoMAE primary** (first run downloads HF weights — pre-cache before a judge demo).
- **Agent 4**: needs faster-whisper + system **ffmpeg** + mediapipe (ideally two venvs). Until then it returns failed/NOT_APPLICABLE without breaking the pipeline.
- **Agent 5**: needs torch + CLIP/SigLIP/SBERT/EasyOCR; otherwise excluded gracefully.

## 11. Known limitations / before deployment

1. **No frontend was included in the uploads**, so none was modified. The backend
   returns frontend-ready JSON with five agent cards' worth of fields; wire your
   existing DeepTrace UI to `POST /api/analyze`.
2. **Agent 4** dual-venv subprocess design is implemented but unverified in this
   build environment (no whisper/ffmpeg here). Validate stage paths on your host.
3. **Agent 3 VideoMAE** and **Agent 5 models** were not executed here (no torch);
   fallback/exclusion paths are tested, the "real" paths need a GPU/CPU host.
4. When Agent 5's models are missing it currently surfaces as NOT_APPLICABLE
   (its own code sets `applicable=False`); functionally it's excluded and visible.
5. `has_audio` uses **ffprobe**; without ffprobe on PATH, videos are treated as
   no-audio and Agent 4 is safely skipped.
6. Status endpoint is in-memory (single process). Use Redis for multi-worker deploys.

## 12. Deployment notes

Frontend on Vercel; backend on Railway/Render/HF Spaces (Vercel can't run the heavy
ML agents). Backend never loads heavy models at startup, exposes `/api/health`, and
allows CORS. Exclude `.venv/` and `outputs/` from deploys (see `.gitignore`).
