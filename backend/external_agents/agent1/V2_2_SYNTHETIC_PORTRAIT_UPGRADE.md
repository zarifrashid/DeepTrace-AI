# Agent 1 V2.2 Synthetic Portrait Upgrade

This review-tuned version upgrades Agent 1 from mostly geometry/identity evidence to a stronger standalone face-image detector for AI-style portraits.

## New signal

`synthetic_portrait_style_score` estimates:

- RGB edge-channel inconsistency / chromatic red-cyan halo
- clean centered portrait composition
- smooth low-detail studio background
- stylized saturation/lighting
- face-level smooth-rendering pressure

## Why it was added

The earlier V2.1 output scored the AI-style portrait too low because the face geometry was clean. That behavior is common for landmark-only detectors. V2.2 adds visual rendering cues so Agent 1 can catch stylized synthetic portraits even when landmarks look normal.

## Expected result on provided samples

With the provided `person2_ai_generated_style.png` and `person3_real_group_photo.jpg`, the package was tested in fallback OpenCV mode and produced approximately:

| Image | Score | Verdict |
|---|---:|---|
| person2_ai_generated_style.png | 0.70 | SUSPICIOUS |
| person3_real_group_photo.jpg | 0.09 | LOW_SUSPICION |

Scores may change slightly when InsightFace/MediaPipe are active because the selected face box can change, but the new synthetic-style branch should still push stylized AI portraits higher and casual real group photos lower.

## Warning

This is a stronger hackathon detector, but not a scientifically perfect detector. A real studio portrait with strong color grading may trigger some synthetic-style cues. Always validate on at least 10 real and 10 AI images before final tuning.
