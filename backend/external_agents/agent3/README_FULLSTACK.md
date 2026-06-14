# DeepTrace Agent 3 FULL STACK Temporal Inspector

This folder now contains the full-stack Agent 3 path you requested:

- OpenCV + NumPy + SSIM + Laplacian
- MediaPipe Face Mesh
- PyTorch
- Transformers
- VideoMAE / TimeSformer model loading
- WhisperX / Wav2Lip integration notes in a separate Agent 4 experimental file

## Why WhisperX and Wav2Lip are separate

WhisperX and Wav2Lip are audio-visual synchronization tools. They belong to DeepTrace **Agent 4**, not Agent 3. Agent 3 should remain temporal **visual** stability: frame motion, flicker, landmark jitter, and video-transformer fake probability.

## Install full stack on Windows

Use Python 3.11:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install --prefer-binary -r requirements-fullstack.txt
```

If `whisperx` fails, install the vision stack first by commenting out `whisperx>=3.1.5` in `requirements-fullstack.txt`, then run Agent 3. WhisperX is only for Agent 4.

## Run full stack Agent 3

Default uses a VideoMAE deepfake model:

```bat
python cli_fullstack.py --file samples\flicker_manipulated_like.mp4 --save
```

If you want it to continue even if the transformer model download fails:

```bat
python cli_fullstack.py --file samples\flicker_manipulated_like.mp4 --save --allow-fallback
```

## Use another VideoMAE model

```bat
python cli_fullstack.py --file test_videos\your_video.mp4 --model-id Vansh180/VideoMae-ffc23-deepfake-detector --save
```

## Use a TimeSformer model

Only use a TimeSformer model if it has fake/real/deepfake labels. A normal action-recognition TimeSformer will load, but its output is not a deepfake probability.

```bat
python cli_fullstack.py --file test_videos\your_video.mp4 --model-type timesformer --model-id YOUR_TIMESFORMER_DEEPFAKE_MODEL --save
```

## Train/fine-tune path

A starter file is included:

```bat
python train_videomae_deepfake.py --dataset dataset --output outputs\videomae-deepfake-finetuned
```

Expected dataset:

```text
dataset/
  train/
    real/*.mp4
    fake/*.mp4
  val/
    real/*.mp4
    fake/*.mp4
```

## Agent 4 experimental audio stack

```bat
python audio_visual_agent4_experimental.py --file samples\flicker_manipulated_like.mp4 --save
```

For Wav2Lip, clone the external repo and provide checkpoint paths. Large checkpoints are not bundled in this ZIP.

## Output meaning

The full-stack score fuses:

- deterministic OpenCV temporal forensics
- MediaPipe landmark instability
- VideoMAE/TimeSformer fake probability, when labels support it

The JSON output includes per-layer evidence, weights, errors, and notes.
