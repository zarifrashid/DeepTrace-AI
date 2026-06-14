# DeepTrace Agent 1 V2.1 — Review-Based Upgrade Notes

This ZIP is upgraded based on the agent review feedback.

## Main issue from review
The previous Agent 1 package listed InsightFace in the stack, but the actual identity drift logic used local color/texture descriptors rather than real face embeddings.

## What changed
- Added optional InsightFace `FaceAnalysis` backend.
- Uses SCRFD/InsightFace detection first when available.
- Uses ArcFace normalized identity embeddings for video identity drift when available.
- Keeps MediaPipe Face Mesh for landmark/geometry explainability.
- Keeps OpenCV Haar and center fallback for reliability on judge laptops.
- Adds backend status and identity backend fields to result JSON.
- Updates identity drift calibration so ArcFace cosine similarity is handled differently from color/texture similarity.

## Important output fields
```json
"backend_status": {
  "insightface_arcface": true/false,
  "mediapipe_face_detection": true/false,
  "mediapipe_face_mesh": true/false,
  "opencv_haar": true/false
},
"real_identity_embedding_available": true/false,
"identity_descriptor_backend": "insightface_arcface" or "color_texture_fallback"
```

## Honest limitation
This ZIP still does not bundle a pretrained ForensicsAdapter/LN-CLIP-DF model. Those should be integrated later from official model repositories. For the BuildFest MVP, Agent 1 is now stronger because identity drift can use real ArcFace embeddings when dependencies load.
