DeepTrace AI Cross-Attention Fusion Patch

This patch contains ONLY the Cross-Attention Fusion upgrade files.
It does not remove assets, dependencies, agents, frontend files, upload logic, routes, or report generation.

How to apply on Windows:
1. Extract your original DeepTrace project ZIP.
2. Open the extracted project folder that contains backend/ and scripts/.
3. Extract this patch ZIP into that folder.
4. Choose Replace / Overwrite when Windows asks.
5. Run:
   cd backend
   python ..\scripts\test_cross_attention_fusion.py

Expected:
All cross-attention fusion tests passed.

Files included:
- backend/deeptrace_core/cross_attention_fusion.py
- backend/deeptrace_core/fusion_features.py
- backend/deeptrace_core/fusion_calibration.py
- backend/deeptrace_core/fusion.py
- backend/deeptrace_core/orchestrator.py
- scripts/test_cross_attention_fusion.py

Verdict logic:
- fusion_score > 0.58 -> MANIPULATED
- fusion_score < 0.42 -> AUTHENTIC
- 0.42 <= fusion_score <= 0.58 -> UNCERTAIN
