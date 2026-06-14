"""
Minimal fine-tuning skeleton for VideoMAE deepfake detection.

Dataset folder expected:
  dataset/
    train/
      real/*.mp4
      fake/*.mp4
    val/
      real/*.mp4
      fake/*.mp4

This is a research/training starter, not required for running inference.
Training a good detector requires GPU, balanced data, and validation.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-model", default="MCG-NJU/videomae-base-finetuned-kinetics")
    parser.add_argument("--output", default="outputs/videomae-deepfake-finetuned")
    args = parser.parse_args()

    print("This file is a documented training starter.")
    print("Recommended path:")
    print("1. Collect FaceForensics++/DFDC-style train/val clips.")
    print("2. Sample 16 frames per video.")
    print("3. Use Hugging Face VideoMAEForVideoClassification with labels: real=0, fake=1.")
    print("4. Train on GPU, validate F1/FPR, then save model to:", args.output)
    print("5. Run inference with:")
    print(f"   python cli_fullstack.py --file your_video.mp4 --model-id {args.output} --save")

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise SystemExit(f"Dataset not found: {dataset}")
    real = list((dataset / "train" / "real").glob("*.mp4"))
    fake = list((dataset / "train" / "fake").glob("*.mp4"))
    print(f"Found train real={len(real)} fake={len(fake)}")
    print("Full training implementation should be added after dataset confirmation to avoid wrong labels/splits.")


if __name__ == "__main__":
    main()
