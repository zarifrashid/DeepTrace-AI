DeepTrace AI — Agent 4/5 Integration Stability Fix

Files patched:
- backend/adapters/agent4_adapter.py
- backend/adapters/agent5_adapter.py
- backend/deeptrace_core/orchestrator.py

What this fixes:
1) Agent 4 no longer disappears as NOT_APPLICABLE for video-with-audio just because an intermediate stage output is missing.
   - Uses native Agent 4 outputs when available.
   - Creates conservative OpenCV mouth fallback if MediaPipe mouth extraction fails.
   - Creates conservative audio-activity pseudo-timestamps if Whisper word timestamps are unavailable.
   - Maps Stage 5 output directly if Stage 6 wrapper rejects the output.
   - Returns a completed low-confidence fallback token instead of missing_required_outputs.

2) Agent 5 no longer loads huge semantic models when caption and OCR are empty.
   - For normal user uploads with no claim/caption/OCR, Agent 5 returns fast no-context output.
   - Heavy Agent 5 model execution is opt-in: set DEEPTRACE_AGENT5_ENABLE_HEAVY=1.
   - If heavy Agent 5 fails, adapter falls back to a deterministic lightweight semantic/OCR consistency check.

3) Orchestrator now actually runs agents in parallel by default.
   - Default max workers: 5.
   - For low-memory PCs, set DEEPTRACE_MAX_AGENT_WORKERS=1 or 2.

Recommended environment defaults for demo/testing:
- Do not set DEEPTRACE_AGENT5_ENABLE_HEAVY unless you are specifically testing caption/OCR semantic mismatch.
- For low RAM CPU machines: set DEEPTRACE_MAX_AGENT_WORKERS=2.

Test command:
python ..\scripts\test_cross_attention_fusion.py

Run server:
uvicorn main:app --reload --host 127.0.0.1 --port 8000
