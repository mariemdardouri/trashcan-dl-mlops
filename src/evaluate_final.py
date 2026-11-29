"""
One evaluation script (replaces evaluate*.py / confusion_matrix.py).
Evaluates a run on val AND test, writes one summary CSV with global + per-class AP.

    python src/evaluate_final.py --run s800_8c --data data/processed/trashcan_v2_8class/data.yaml
    python src/evaluate_final.py --run baseline_old --weights runs/detect/trashcan_yolo11n_exp6_combined/weights/best.pt --data data/processed/trashcan_v2_8class/data.yaml
"""
import argparse, csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--splits", default="val,test", help="comma list, e.g. val  (use val for data.yaml files without a test split)")
    a = ap.parse_args()

    w = Path(a.weights) if a.weights else ROOT / "runs" / "detect" / a.run / "weights" / "best.pt"
    model = YOLO(str(w))
    imgsz = a.imgsz or model.overrides.get("imgsz", 640)
    out = ROOT / "runs" / "evaluation" / f"{a.run}_final"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in a.splits.split(","):
        # conf=0.001 is the standard setting for mAP; P/R/F1 are at the best-F1 confidence
        m = model.val(data=a.data, split=split, imgsz=imgsz, batch=8, workers=0,
                      conf=0.001, iou=0.6, plots=True,
                      project=str(out), name=split, exist_ok=True)
        p, r = float(m.box.mp), float(m.box.mr)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"\n[{split}] P={p:.3f} R={r:.3f} F1={f1:.3f} mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f}")
        rows.append([split, "ALL", p, r, f1, float(m.box.map50), float(m.box.map)])
        for i, idx in enumerate(m.box.ap_class_index):
            rows.append([split, model.names[int(idx)], float(m.box.p[i]), float(m.box.r[i]),
                         float(m.box.f1[i]), float(m.box.ap50[i]), float(m.box.ap[i])])

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "class", "precision", "recall", "f1", "mAP50", "mAP50-95"])
        wr.writerows(rows)
    print("\nSaved:", out / "summary.csv")
    print("Report the TEST numbers. Val was used to pick best.pt.")


if __name__ == "__main__":
    main()