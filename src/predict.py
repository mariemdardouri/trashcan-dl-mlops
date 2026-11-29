"""
Replaces your old predict.py. Works with ANY run name or weights path.

    python src/predict.py --source data/processed/trashcan_v2_8class/images/test --run s800_8c
    python src/predict.py --source some_image.jpg --weights runs/detect/s800_m6/weights/best.pt --conf 0.25
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--run", help="run name inside runs/detect, e.g. s800_8c")
    ap.add_argument("--weights", help="explicit path to a .pt file")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--device", default="0")
    ap.add_argument("--output", default="runs/predictions")
    a = ap.parse_args()

    if a.weights:
        w = Path(a.weights)
    elif a.run:
        w = ROOT / "runs" / "detect" / a.run / "weights" / "best.pt"
    else:
        raise SystemExit("Give --run or --weights")
    if not w.exists():
        raise FileNotFoundError(w)
    if not Path(a.source).exists():
        raise FileNotFoundError(a.source)

    name = a.run or w.parent.parent.name
    res = YOLO(str(w)).predict(source=a.source, imgsz=a.imgsz, conf=a.conf, device=a.device,
                               save=True, save_txt=True, save_conf=True,
                               project=str(ROOT / a.output), name=name, exist_ok=True)
    n = sum(len(r.boxes) for r in res if r.boxes is not None)
    print(f"Images: {len(res)}  detections: {n}  saved in {ROOT / a.output / name}")


if __name__ == "__main__":
    main()
