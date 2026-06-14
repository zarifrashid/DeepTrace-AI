# DeepTrace Ollama JSON Hotfix

This hotfix keeps the LLM layer post-fusion only and does not modify agents, fusion, cross-attention, calibration, thresholds, upload, or frontend.

It fixes local Ollama fallback caused by small models returning malformed JSON. Ollama now uses a marker format:

```text
<<REPORT_EN>>
...
<<REPORT_BN>>
...
<<END_REPORT>>
```

The same validation still locks verdict, fusion score, confidence, uncertainty, and agent outputs.

Run from backend:

```cmd
python ..\scripts\test_llm_reporter.py
python ..\scripts\test_cross_attention_fusion.py
```

Enable Ollama:

```cmd
set DEEPTRACE_LLM_REPORTS=1
set DEEPTRACE_LLM_PROVIDER=ollama
set DEEPTRACE_LLM_MODEL=qwen2.5:3b
set DEEPTRACE_OLLAMA_URL=http://127.0.0.1:11434/api/chat
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
