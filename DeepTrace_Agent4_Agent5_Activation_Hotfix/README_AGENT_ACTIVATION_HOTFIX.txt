DeepTrace AI — Agent 4/5 Activation Hotfix
==========================================

Purpose:
- Keeps Agent 4 (Audio-Visual Sync) and Agent 5 (Semantic Context) visible as Cross-Attention tokens when heavy runtime dependencies are missing.
- Does NOT fake evidence.
- Does NOT change internal agent code.
- Does NOT touch frontend, routes, upload logic, report generation, or agent models.
- Only updates adapters:
  backend/adapters/agent4_adapter.py
  backend/adapters/agent5_adapter.py

What changes:
1) Agent 4
   If video has audio but Agent 4 stage outputs are missing because a dependency/stage failed, it now returns:
   status=completed, model_backend=fallback, score=0.5, low confidence, high uncertainty.
   This prevents the AV modality from disappearing from fusion while avoiding overclaiming.

2) Agent 5
   If semantic embedding/OCR dependencies are missing, it now returns:
   status=completed, model_backend=fallback, neutral/low-confidence score.
   If caption/OCR text exists, it can add weak text-context evidence only.

How to apply:
1. Extract this ZIP inside your FULL DeepTrace project folder, not the patch-only folder.
2. Replace existing files when Windows asks.
3. Run from full project backend:
   cd backend
   .venv\Scripts\activate
   python ..\scripts\test_cross_attention_fusion.py
   uvicorn main:app --reload --host 127.0.0.1 --port 8000

Important:
This hotfix makes the fusion system more stable and keeps all tokens visible, but real detection quality still depends on installing each agent's real dependencies.
