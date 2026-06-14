# DeepTrace Fusion Calibration v2 — AI Sensitivity Patch

This patch improves the existing Cross-Attention heuristic fusion without changing agents, upload routes, frontend code, or report generation.

## What changed

- Adds multi-agent AI-generation coalition calibration inside `backend/deeptrace_core/cross_attention_fusion.py`.
- Keeps the old verdict thresholds exactly:
  - `fusion_score > 0.58` => `MANIPULATED`
  - `fusion_score < 0.42` => `AUTHENTIC`
  - otherwise `UNCERTAIN`
- Prevents one low-reliability authentic-looking agent, especially Agent 2 under blur/compression/low reliability, from cancelling multiple suspicious AI-generation cues.
- Adds explainable interaction records:
  - `image_ai_generation_coalition`
  - `video_ai_generation_coalition`
- Adds regression tests for AI image/video calibration and clean real-video behavior.

## Why

Earlier results showed real videos/images usually went clearly AUTHENTIC, but AI-generated images/videos stayed stuck in UNCERTAIN even when multiple agents were suspicious. This patch uses cross-agent evidence patterns instead of sample names or hardcoded filenames.

## How to apply

Stop the backend first, then extract this ZIP in the root of your full DeepTrace project:

```cmd
cd "C:\Users\Neloy\Downloads\DeepTrace_Work\Deep_Trace Ai share"
tar -xf "%USERPROFILE%\Downloads\DeepTrace_Fusion_Calibration_v2_AI_Sensitivity_Patch.zip"
```

Then test:

```cmd
cd backend
.venv\Scripts\activate
python ..\scripts\test_cross_attention_fusion.py
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

## Expected behavior

- Clear real samples should remain AUTHENTIC.
- AI images with strong facial synthetic-style evidence plus image inconsistency should now cross MANIPULATED.
- AI videos with temporal instability plus supporting facial/audio/visual cues should now cross MANIPULATED more often.
- Truly conflicting or weak evidence still remains UNCERTAIN.
