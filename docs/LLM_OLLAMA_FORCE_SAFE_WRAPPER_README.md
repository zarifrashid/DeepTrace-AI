# DeepTrace LLM Ollama Force Safe Wrapper Patch

This patch changes only `backend/deeptrace_core/llm_reporter.py`.

Purpose:
- Keep the optional LLM forensic report enabled with free local Ollama.
- Avoid falling back only because qwen2.5 ignores JSON or marker formatting.
- Keep verdict, fusion score, confidence, uncertainty, agents, weights, and recommendation locked.

Behavior:
- If Ollama returns valid JSON/marker output, DeepTrace uses it after validation.
- If Ollama returns free-form text, DeepTrace wraps that LLM output inside a deterministic locked forensic report.
- If Ollama times out, is not running, or returns empty output, DeepTrace still falls back to the rule-based report.

Recommended command settings:

```cmd
set DEEPTRACE_LLM_REPORTS=1
set DEEPTRACE_LLM_PROVIDER=ollama
set DEEPTRACE_LLM_MODEL=qwen2.5:3b
set DEEPTRACE_OLLAMA_URL=http://127.0.0.1:11434/api/chat
set DEEPTRACE_LLM_TIMEOUT_SECONDS=90
set DEEPTRACE_LLM_MAX_TOKENS=420
set DEEPTRACE_LLM_NUM_CTX=4096
```

Expected success fields:

```json
"report_source": "llm",
"explanation_backend": "llm",
"llm_metadata": {
  "used": true,
  "provider": "ollama",
  "validated": true,
  "classification_locked": true
}
```
