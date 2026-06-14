# Agent 1 V2.4 — Learned Model Interface + Calibration Upgrade

This version fixes the main review issues that kept Agent 1 below 9/10:

1. Version names are now consistent: `2.4.0`.
2. `execution_mode` is reported in `result.json`:
   - `FULL_PLUS_LEARNED_MODEL`
   - `FULL_HEURISTIC_MODE`
   - `PARTIAL_MODE`
   - `FALLBACK_MODE`
3. Optional real ONNX learned face-forgery adapter added:
   - put model at `models/face_forgery.onnx`
   - outputs appear in `learned_adapter_available`, `model_detector_score`, and `heuristic_forgery_score`
4. Added batch evaluation and calibration tools.
5. Removed stale generated outputs from the ZIP.

## Important

Without a real trained model file, Agent 1 remains a strong heuristic forensic agent. For the highest standalone score, you must add a trained model and calibrate thresholds on your own real/fake validation set.
