"""
One training script for every new run (replaces train_exp*.py).
MLflow logging is automatic in Ultralytics when `mlflow` is installed.

Examples (project root):
    python src/train_final.py --model yolo11s.pt --data data/processed/trashcan_v2_8class/data.yaml --imgsz 800 --name s800_8c
    python src/train_final.py --model yolo11s.pt --data data/processed/trashcan_v2_merged6/data.yaml --imgsz 800 --name s800_m6
    python src/train_final.py --resume runs/detect/s800_8c/weights/last.pt   # if it crashed / laptop slept
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--data")
    ap.add_argument("--name")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=-1)   # -1 = auto (uses ~60% of VRAM)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume")
    a = ap.parse_args()

    if a.resume:
        import torch
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if ck.get("optimizer") is None or ck.get("epoch", -1) == -1:
            raise SystemExit("This run already finished (checkpoint is stripped). Nothing to resume.")
        YOLO(a.resume).train(resume=True)
        return

    model = YOLO(a.model)
    model.train(
        data=str(ROOT / a.data) if not Path(a.data).is_absolute() else a.data,
        epochs=a.epochs, patience=25,
        imgsz=a.imgsz, batch=a.batch,
        cos_lr=True, close_mosaic=10,
        optimizer="AdamW", lr0=0.001, weight_decay=0.0005,   # more stable than 'auto' on small data
        warmup_epochs=2,
        # augmentation: moderate, colour shift kept mild (colour = material cue)
        mosaic=1.0, scale=0.5, translate=0.1, fliplr=0.5,
        hsv_h=0.01, hsv_s=0.5, hsv_v=0.4, erasing=0.2,
        cls=1.0,
        workers=4, cache=False, amp=True, seed=a.seed,
        project=str(ROOT / "runs" / "detect"), name=a.name, exist_ok=False,
        plots=True,
    )


if __name__ == "__main__":
    main()