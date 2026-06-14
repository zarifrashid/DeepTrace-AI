# DeepTrace LLM Ollama Placeholder Output Hotfix

This patch only updates `backend/deeptrace_core/llm_reporter.py`.

Purpose:
- Prevent small local Ollama models from copying placeholder strings such as `<English report here>` or `<Bangla report here>` into the final report.
- Reject placeholder/too-short local reports instead of marking them as valid.
- Keep the deterministic locked classification summary.

Protected components not changed:
- all forensic agents
- Cross-Attention Fusion
- Fusion Calibration v2
- verdict thresholds
- upload flow
- frontend
