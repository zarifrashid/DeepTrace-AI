from __future__ import annotations

import argparse
import csv
from pathlib import Path


def f1_score(tp, fp, fn):
    if tp == 0:
        return 0.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV from tools/batch_eval.py")
    args = ap.parse_args()
    rows = []
    with Path(args.csv).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((int(r["label"]), float(r["score"])))
            except Exception:
                pass
    if not rows:
        raise SystemExit("No valid rows found.")

    best = None
    for i in range(5, 96):
        thr = i / 100
        tp = fp = tn = fn = 0
        for label, score in rows:
            pred = 1 if score >= thr else 0
            if label == 1 and pred == 1: tp += 1
            elif label == 0 and pred == 1: fp += 1
            elif label == 0 and pred == 0: tn += 1
            elif label == 1 and pred == 0: fn += 1
        acc = (tp + tn) / len(rows)
        f1 = f1_score(tp, fp, fn)
        item = (f1, acc, thr, tp, fp, tn, fn)
        if best is None or item > best:
            best = item

    f1, acc, thr, tp, fp, tn, fn = best
    print("Best suspicious threshold:", round(thr, 3))
    print("F1:", round(f1, 3), "Accuracy:", round(acc, 3))
    print({"TP": tp, "FP": fp, "TN": tn, "FN": fn})
    print("Use this threshold only after checking false positives manually.")


if __name__ == "__main__":
    main()
