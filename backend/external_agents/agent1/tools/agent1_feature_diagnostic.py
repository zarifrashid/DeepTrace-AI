from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

FEATURES = [
    "score",
    "model_detector_score",
    "learned_forgery_score",
    "heuristic_forgery_score",
    "synthetic_style_score",
    "face_boundary_score",
    "landmark_geometry_score",
    "chromatic_halo_score",
    "portrait_composition_score",
    "face_quality_score",
]

THRESHOLDS = [0.20,0.23,0.25,0.27,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.78,0.80]


def get_feature(result: dict, name: str):
    if name == "score":
        return result.get("score")
    ev = result.get("evidence", {}) or {}
    if name in ev:
        return ev.get(name)
    frames = result.get("frame_results") or []
    if frames and isinstance(frames[0], dict):
        return frames[0].get(name)
    return None


def metrics(scores, labels, t):
    tp = sum((s >= t and y == 1) for s, y in zip(scores, labels))
    fp = sum((s >= t and y == 0) for s, y in zip(scores, labels))
    tn = sum((s < t and y == 0) for s, y in zip(scores, labels))
    fn = sum((s < t and y == 1) for s, y in zip(scores, labels))
    acc = (tp + tn) / max(1, len(labels))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return tp, fp, tn, fn, acc, precision, recall, f1


def load_results(root: Path):
    rows = []
    for p in sorted(root.glob("*/result.json")):
        folder = p.parent.name
        if folder.startswith("0_"):
            label = 0
        elif folder.startswith("1_"):
            label = 1
        else:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append((label, p, data))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Analyze Agent 1 raw feature thresholds from outputs/batch_eval/*/result.json")
    ap.add_argument("--runs", default="outputs/batch_eval", help="Folder containing per-image batch result folders")
    args = ap.parse_args()

    root = Path(args.runs)
    rows = load_results(root)
    if not rows:
        print("No result.json files found. Run batch_eval_memorysafe.py first.")
        return

    labels_all = [r[0] for r in rows]
    print(f"Loaded {len(rows)} result files | real={labels_all.count(0)} fake={labels_all.count(1)}")

    for feat in FEATURES:
        vals = []
        labels = []
        for label, _, data in rows:
            v = get_feature(data, feat)
            try:
                v = float(v)
            except Exception:
                continue
            vals.append(v)
            labels.append(label)
        if not vals or len(set(labels)) < 2:
            continue
        real_vals = [v for v,y in zip(vals,labels) if y == 0]
        fake_vals = [v for v,y in zip(vals,labels) if y == 1]
        print("\n===", feat, "===")
        print("real_avg=", round(mean(real_vals),4), "fake_avg=", round(mean(fake_vals),4), "real_n=", len(real_vals), "fake_n=", len(fake_vals))
        best = None
        safe = None
        print("threshold accuracy precision recall f1 TP FP TN FN")
        for t in THRESHOLDS:
            tp, fp, tn, fn, acc, prec, rec, f1 = metrics(vals, labels, t)
            print(t, round(acc,3), round(prec,3), round(rec,3), round(f1,3), tp, fp, tn, fn)
            if best is None or f1 > best[-1]:
                best = (t,tp,fp,tn,fn,acc,prec,rec,f1)
            # safer forensic threshold: false positive rate <= 10% on real images
            fpr = fp / max(1, fp + tn)
            if fpr <= 0.10:
                if safe is None or rec > safe[7]:
                    safe = (t,tp,fp,tn,fn,acc,prec,rec,f1)
        if best:
            t,tp,fp,tn,fn,acc,prec,rec,f1 = best
            print("BEST_F1", {"threshold":t,"accuracy":round(acc,3),"precision":round(prec,3),"recall":round(rec,3),"f1":round(f1,3),"TP":tp,"FP":fp,"TN":tn,"FN":fn})
        if safe:
            t,tp,fp,tn,fn,acc,prec,rec,f1 = safe
            print("SAFE_FPR<=10%", {"threshold":t,"accuracy":round(acc,3),"precision":round(prec,3),"recall":round(rec,3),"f1":round(f1,3),"TP":tp,"FP":fp,"TN":tn,"FN":fn})

if __name__ == "__main__":
    main()
