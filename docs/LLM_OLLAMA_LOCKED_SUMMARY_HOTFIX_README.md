# DeepTrace LLM Ollama Locked Summary Hotfix

This patch updates only `backend/deeptrace_core/llm_reporter.py` and `scripts/test_llm_reporter.py`.

Why: small local Ollama models may return a good explanation but omit the exact locked verdict/percentages, causing validation fallback.

Fix: for `DEEPTRACE_LLM_PROVIDER=ollama`, DeepTrace prepends a deterministic Locked Classification Summary generated from the already-computed fusion result before validating the report. This keeps the LLM explanation-only and preserves all locked values.

No agents, Cross-Attention Fusion, Fusion Calibration v2, thresholds, upload flow, or frontend files are changed.
