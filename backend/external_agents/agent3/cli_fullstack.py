"""Command-line runner for DeepTrace Agent 3 FULL STACK version."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_agent import result_to_pretty_json
from temporal_agent_fullstack import (
    DEFAULT_DEEPFAKE_VIDEOMAE_MODEL,
    FullStackTemporalConfig,
    FullStackTemporalConsistencyAgent,
)


def label(score: float) -> str:
    if score >= 0.65:
        return "HIGH TEMPORAL SUSPICION"
    if score >= 0.40:
        return "MODERATE TEMPORAL SUSPICION"
    return "LOW TEMPORAL SUSPICION"


def main() -> None:
    parser = argparse.ArgumentParser(description="Test DeepTrace Agent 3 full-stack temporal inspector.")
    parser.add_argument("--file", "-f", required=True, help="Path to image/video file")
    parser.add_argument("--model-id", default=DEFAULT_DEEPFAKE_VIDEOMAE_MODEL, help="HF model id")
    parser.add_argument("--model-type", default="videomae", choices=["videomae", "timesformer", "auto"])
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--deep-frames", type=int, default=16)
    parser.add_argument("--resize-width", type=int, default=480)
    parser.add_argument("--allow-fallback", action="store_true", help="Continue even if MediaPipe/deep model fails")
    parser.add_argument("--scan-windows", type=int, default=5, help="Upgrade V3: number of short/overlapping local windows to scan")
    parser.add_argument("--no-robust-fusion", action="store_true", help="Disable upgraded V3 local-window/face-ROI fusion and use old linear score")
    parser.add_argument("--no-face-crop-transformer", action="store_true", help="Disable V3 face-crop transformer assistive evidence")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    cfg = FullStackTemporalConfig(
        max_frames=args.max_frames,
        resize_width=args.resize_width,
        num_deep_frames=args.deep_frames,
        deep_model_id=args.model_id,
        deep_model_type=args.model_type,
        require_deep_model=not args.allow_fallback,
        require_mediapipe=not args.allow_fallback,
        scan_windows=args.scan_windows,
        robust_fusion=not args.no_robust_fusion,
        face_crop_transformer=not args.no_face_crop_transformer,
    )
    result = FullStackTemporalConsistencyAgent(cfg).analyze(args.file)
    score = float(result.get("score", 0.5))

    print("\n================ DeepTrace Agent 3 FULL STACK Result ================")
    print(f"File: {args.file}")
    print(f"Agent: {result.get('agent_name')}")
    print(f"Score: {result.get('score')}  →  {label(score)}")
    ev = result.get("evidence", {})
    if ev.get("legacy_linear_score") is not None:
        print(f"Legacy linear score: {ev.get('legacy_linear_score')}  |  Upgrade v3 robust fusion: {ev.get('agent3_upgrade_v3')}")
    print(f"Processing time: {result.get('processing_time')}s")
    if result.get("error"):
        print(f"ERROR/WARNING: {result.get('error')}")
    print("--------------------------------------------------------------------")
    print(f"OpenCV optical flow anomaly:  {ev.get('optical_flow_anomaly')}")
    print(f"OpenCV flickering score:      {ev.get('flickering_score')}")
    print(f"OpenCV sharpness score:       {ev.get('sharpness_inconsistency')}")
    layers = ev.get("full_stack_layers", {})
    print(f"MediaPipe Face Mesh:          {json.dumps(layers.get('mediapipe_face_mesh'), ensure_ascii=False)}")
    print(f"Face ROI Temporal:            {json.dumps(layers.get('face_roi_temporal_forensics'), ensure_ascii=False)}")
    print(f"Transformer Video Model:      {json.dumps(layers.get('transformer_video_model'), ensure_ascii=False)[:1200]}")
    print(f"Face-Crop Transformer:        {json.dumps(layers.get('face_crop_transformer_model'), ensure_ascii=False)[:1200]}")
    local_scan = ev.get("localized_window_scan", {})
    if local_scan.get("enabled"):
        print(f"Localized window peak:       {local_scan.get('peak_score')} across {local_scan.get('windows_analyzed')} windows")
        top_windows = local_scan.get("top_windows") or []
        if top_windows:
            best = top_windows[0]
            print(f"Best suspicious window:      {best.get('start_sec')}s–{best.get('end_sec')}s | score {best.get('score')}")
    print("--------------------------------------------------------------------")
    print(result_to_pretty_json(result))

    if args.save:
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"{Path(args.file).stem}_temporal_fullstack_v3_result.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved result to: {out_path}")


if __name__ == "__main__":
    main()
