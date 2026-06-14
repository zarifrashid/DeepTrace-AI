"""Command-line tester for DeepTrace Agent 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_agent import TemporalConsistencyAgent, TemporalAgentConfig, result_to_pretty_json


def label(score: float) -> str:
    if score >= 0.65:
        return "HIGH TEMPORAL SUSPICION"
    if score >= 0.40:
        return "MODERATE TEMPORAL SUSPICION"
    return "LOW TEMPORAL SUSPICION"


def main() -> None:
    parser = argparse.ArgumentParser(description="Test DeepTrace Agent 3 on an image/video file.")
    parser.add_argument("--file", "-f", required=True, help="Path to image/video file")
    parser.add_argument("--max-frames", type=int, default=30, help="Max sampled frames from video")
    parser.add_argument("--resize-width", type=int, default=480, help="Resize video width before analysis")
    parser.add_argument("--save", action="store_true", help="Save result JSON to outputs/")
    args = parser.parse_args()

    config = TemporalAgentConfig(max_frames=args.max_frames, resize_width=args.resize_width)
    agent = TemporalConsistencyAgent(config=config)
    result = agent.analyze(args.file)

    print("\n================ DeepTrace Agent 3 Result ================")
    print(f"File: {args.file}")
    print(f"Agent: {result.get('agent_name')}")
    print(f"Score: {result.get('score')}  →  {label(float(result.get('score', 0.5)))}")
    print(f"Processing time: {result.get('processing_time')}s")
    print("---------------------------------------------------------")
    evidence = result.get("evidence", {})
    print(f"Optical flow anomaly:      {evidence.get('optical_flow_anomaly')}")
    print(f"Flickering score:          {evidence.get('flickering_score')}")
    print(f"Sharpness inconsistency:   {evidence.get('sharpness_inconsistency')}")
    print(f"Suspicious frames:         {evidence.get('suspicious_frames')}")
    print(f"Suspicious timestamps:     {evidence.get('suspicious_timestamps')}")
    print(f"Face detection rate:       {evidence.get('face_detection_rate')}")
    print("---------------------------------------------------------")
    if result.get("error"):
        print(f"Error: {result.get('error')}")
    print(result_to_pretty_json(result))

    if args.save:
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        input_name = Path(args.file).stem
        out_path = out_dir / f"{input_name}_temporal_result.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved result to: {out_path}")


if __name__ == "__main__":
    main()
