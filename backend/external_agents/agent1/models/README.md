# Optional learned face-forgery model

For highest standalone Agent 1 accuracy, place a real trained ONNX face-forgery model here:

```text
models/face_forgery.onnx
```

Recommended model families to export/use:

- FaceForensics++ trained Xception/EfficientNet face classifier
- SBI / self-blended-images detector
- DFDC-trained face classifier
- ForensicsAdapter / CLIP-based face forgery detector exported to ONNX

Expected input/output:

- Input: RGB face crop, usually `1x3x224x224`, ImageNet normalization.
- Output: fake probability/logit, or two-class logits where class 1 means fake.

If this file is absent, Agent 1 still runs with InsightFace + MediaPipe + heuristic forensic signals, but `learned_adapter_available` will be false.
