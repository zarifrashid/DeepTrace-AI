# DeepTrace Agent 3 V3 — Temporal Stability Inspector Upgrade

## What changed from V2

V3 keeps the working V2 stack and adds safer accuracy improvements that do not require training a new model before the event.

### Added in V3

1. **Face-ROI temporal forensics**
   - Crops the face region across frames.
   - Measures face-only flicker, face-only sharpness instability, and face-only luminance instability.
   - This helps when the full frame looks smooth but the generated/manipulated face region is unstable.

2. **Optional face-crop VideoMAE evidence**
   - Runs the same VideoMAE checkpoint on cropped face frames.
   - Uses face-crop transformer score only as an assistive signal when it is stronger than the full-frame score.
   - Avoids punishing real videos when full-frame classifier is confident real.

3. **Overlapping/adaptive local-window scan**
   - V2 scanned short windows.
   - V3 also adds overlapping/adaptive windows with a cap to avoid CPU blow-up.
   - This is useful because modern AI artifacts can appear only briefly.

4. **Confidence and uncertainty output**
   - Reports confidence based on evidence agreement and distance from the decision boundary.
   - Useful for judge-facing explainability.

5. **Clean V3 report schema**
   - `agent_name`: `temporal_stability_fullstack_v3`
   - `agent3_upgrade_v3`: `true`
   - Adds `face_roi_temporal_forensics`, `face_crop_transformer_model`, and `confidence_calibration` evidence blocks.

## Stack

- Python 3.11
- OpenCV
- NumPy
- scikit-image SSIM
- MediaPipe Face Mesh
- PyTorch
- Torchvision
- Hugging Face Transformers
- VideoMAE deepfake checkpoint
- FastAPI / Uvicorn for backend integration

## Honest limitation

V3 improves Agent 3, but Agent 3 is still a temporal evidence agent, not the final DeepTrace verdict. Smooth modern AI videos may still require evidence from the other agents: facial geometry, lighting physics, audio-visual sync, semantic context, and fusion.
