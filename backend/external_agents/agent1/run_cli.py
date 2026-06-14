from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make local src import work without installing as package.
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent1 import analyze_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DeepTrace Agent 1 — Facial Geometry Inspector V2.1")
    parser.add_argument("--input", required=True, help="Path to image or video")
    parser.add_argument("--output", default="outputs/agent1_run", help="Output directory")
    parser.add_argument("--max-frames", type=int, default=12, help="Maximum video frames to sample")
    args = parser.parse_args()

    result = analyze_file(args.input, args.output, max_frames=args.max_frames)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nSaved result to: {Path(args.output) / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
