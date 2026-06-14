# DeepTrace Agent 3 V2 Upgrade Notes

This upgrade improves Agent 3 for modern AI/deepfake videos where old cues like blinking and simple boundary flicker may fail.

## What changed

1. **Localized window scan**
   - The old version analyzed one global frame sample.
   - V2 scans multiple short windows across the video.
   - This catches brief temporal artifacts that can be averaged away in a smooth AI video.

2. **Robust fusion v2**
   - The old linear score is still saved as `legacy_linear_score`.
   - The final score now fuses:
     - legacy global score
     - localized peak score
     - strongest explainable evidence peak
     - conservative artifact boosts for very strong landmark/sharpness/flicker cues

3. **Mouth-motion irregularity**
   - MediaPipe Face Mesh now reports a lightweight LipForensics-inspired mouth-motion cue.
   - This is not the real LipForensics model, but it improves explainability around lip/mouth temporal behavior.

4. **Stable dependency pins**
   - `mediapipe==0.10.14`
   - `numpy==1.26.4`
   - `opencv-python==4.9.0.80`
   - `opencv-contrib-python==4.9.0.80`
   - `protobuf==4.25.3`
   - `transformers==4.41.2`
   - `torch==2.3.0`

## How to run

```bat
python cli_fullstack.py --file test_videos\fake\fake1.mp4 --save --allow-fallback
```

Optional stronger scan:

```bat
python cli_fullstack.py --file test_videos\fake\fake1.mp4 --save --allow-fallback --scan-windows 7
```

Compare with old linear score:

```bat
python cli_fullstack.py --file test_videos\fake\fake1.mp4 --save --allow-fallback --no-robust-fusion
```

## Honest limitation

This upgrade does not magically catch every AI video. Modern generated videos can be temporally smooth. Agent 3 should still be presented as one evidence layer in the full 5-agent DeepTrace fusion system.
