from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import traceback
from pathlib import Path

# Reduce CPU RAM spikes from ONNX/OpenCV/BLAS thread pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent1.analyzer import FacialGeometryInspectorV2

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".mov", ".avi", ".mkv", ".webm"}
FIELDNAMES = [
    "path",
    "label",
    "score",
    "verdict",
    "confidence",
    "uncertainty",
    "execution_mode",
    "learned_adapter_available",
    "error",
]


def iter_files(folder: Path, limit: int | None = None):
    count = 0
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in EXTS:
            yield p
            count += 1
            if limit is not None and count >= limit:
                return


def safe_row(media: Path, label: int, error: str):
    return {
        "path": str(media),
        "label": label,
        "score": "",
        "verdict": "ERROR",
        "confidence": "",
        "uncertainty": "",
        "execution_mode": "ERROR",
        "learned_adapter_available": "",
        "error": error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="Folder containing real images/videos")
    ap.add_argument("--fake", required=True, help="Folder containing AI/fake images/videos")
    ap.add_argument("--output", default="outputs/batch_eval.csv")
    ap.add_argument("--max-frames", type=int, default=12)
    ap.add_argument("--limit-per-class", type=int, default=0, help="0 = no limit")
    args = ap.parse_args()

    out_csv = ROOT / args.output
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    limit = args.limit_per_class if args.limit_per_class and args.limit_per_class > 0 else None

    print("Loading Agent 1 once. This avoids reloading InsightFace/ONNX for every image...")
    inspector = FacialGeometryInspectorV2()
    print("Agent loaded. Starting batch evaluation.")

    total = 0
    errors = 0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for label, folder in [(0, Path(args.real)), (1, Path(args.fake))]:
            for media in iter_files(folder, limit=limit):
                total += 1
                run_dir = ROOT / "outputs" / "batch_eval" / f"{label}_{media.stem}"
                try:
                    result = inspector.analyze(media, output_dir=run_dir, max_frames=args.max_frames)
                    row = {
                        "path": str(media),
                        "label": label,
                        "score": result.get("score"),
                        "verdict": result.get("verdict"),
                        "confidence": result.get("confidence"),
                        "uncertainty": result.get("uncertainty"),
                        "execution_mode": result.get("evidence", {}).get("execution_mode"),
                        "learned_adapter_available": result.get("evidence", {}).get("learned_adapter_available"),
                        "error": result.get("error"),
                    }
                except Exception as exc:
                    errors += 1
                    row = safe_row(media, label, f"{type(exc).__name__}: {exc}")
                    print("ERROR on", media, "=>", row["error"])
                    traceback.print_exc(limit=1)

                writer.writerow(row)
                f.flush()
                print(row)
                gc.collect()

    print(f"Saved: {out_csv}")
    print(f"Processed: {total} files | Errors: {errors}")


if __name__ == "__main__":
    main()
