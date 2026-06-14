# DeepTrace LLM Explanation Layer

This patch adds an optional post-fusion LLM explanation layer. It does not modify any forensic agent, Cross-Attention Fusion, Fusion Calibration v2, verdict threshold, score, upload route, or frontend.

The LLM is only a report writer. The final classification stays locked from the existing fusion result.

## Providers

### Free local provider: Ollama

Install Ollama for Windows, then pull a model:

```cmd
ollama --version
ollama pull qwen2.5:3b
ollama run qwen2.5:3b
```

Enable DeepTrace LLM reports with Ollama:

```cmd
set DEEPTRACE_LLM_REPORTS=1
set DEEPTRACE_LLM_PROVIDER=ollama
set DEEPTRACE_LLM_MODEL=qwen2.5:3b
set DEEPTRACE_OLLAMA_URL=http://127.0.0.1:11434/api/chat
```

Then start the backend:

```cmd
cd backend
.venv\Scripts\activate
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Expected successful metadata:

```json
"report_source": "llm",
"explanation_backend": "llm",
"llm_metadata": {
  "used": true,
  "provider": "ollama",
  "model": "qwen2.5:3b",
  "validated": true,
  "classification_locked": true
}
```

If Ollama is not running, the model is missing, or output validation fails, DeepTrace automatically falls back to the existing rule-based report.

### OpenAI provider

OpenAI remains supported:

```cmd
set DEEPTRACE_LLM_REPORTS=1
set DEEPTRACE_LLM_PROVIDER=openai
set DEEPTRACE_LLM_MODEL=gpt-4o-mini
set OPENAI_API_KEY=<your_api_key>
```

OpenAI requires API billing/quota. ChatGPT Plus does not automatically include OpenAI API quota.

## Tests

From project root/backend setup:

```cmd
cd backend
.venv\Scripts\activate
python ..\scripts\test_llm_reporter.py
python ..\scripts\test_cross_attention_fusion.py
```

The test suite covers:

- LLM disabled fallback
- OpenAI missing-key fallback
- Mock OpenAI success
- Mock invalid OpenAI output fallback
- Mock wrong-score fallback
- Ollama connection-failure fallback
- Mock Ollama success
- Mock invalid Ollama output fallback

## Safety guarantees

The LLM reporter never changes:

- verdict
- fusion_score
- raw_score
- confidence
- uncertainty
- agent_scores
- attention_weights
- weights_used
- fusion_backend
- cross_modal_interactions
- recommendation
- agent_results
- thresholds

The LLM receives only a sanitized evidence packet, never raw media.
