# DeepTrace LLM Ollama Strict JSON Mode Hotfix

This patch only updates the LLM reporter layer.

It changes Ollama prompting from marker-format output to Ollama API JSON mode (`format: "json"`), because qwen2.5:3b sometimes ignored the REPORT_EN/REPORT_BN markers.

Unchanged:
- forensic agents
- Cross-Attention Fusion
- Fusion Calibration v2
- verdict thresholds
- upload/frontend flow
- locked scores and verdict safety validation

Recommended environment:

```cmd
set DEEPTRACE_LLM_REPORTS=1
set DEEPTRACE_LLM_PROVIDER=ollama
set DEEPTRACE_LLM_MODEL=qwen2.5:3b
set DEEPTRACE_OLLAMA_URL=http://127.0.0.1:11434/api/chat
set DEEPTRACE_LLM_TIMEOUT_SECONDS=90
set DEEPTRACE_LLM_MAX_TOKENS=900
set DEEPTRACE_LLM_NUM_CTX=4096
```
