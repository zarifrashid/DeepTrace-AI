from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent2 import Agent2LightingPhysics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepTrace Agent 2 Lighting & Physics Inspector")
    parser.add_argument("--input", "-i", required=True, help="Path to image/video")
    parser.add_argument("--output", "-o", default="outputs/agent2_result", help="Output directory")
    parser.add_argument("--max-frames", type=int, default=12, help="Max frames for video analysis")
    parser.add_argument("--max-side", type=int, default=1024, help="Resize largest side to this many pixels")
    args = parser.parse_args()

    agent = Agent2LightingPhysics(max_frames=args.max_frames, max_side=args.max_side)
    result = agent.analyze(args.input, args.output)
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    print(f"\nSaved result to: {Path(args.output) / 'result.json'}")
    for name, path in result.artifacts.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
