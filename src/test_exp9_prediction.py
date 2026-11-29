
from pathlib import Path
from rfdetr import RFDETRSmall

PROJECT_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    PROJECT_DIR / "runs" / "rfdetr" /
    "exp9_rfdetr_small_workers2" / "checkpoint_best_ema.pth"
)

IMAGE_DIR = (
    PROJECT_DIR / "data" / "processed" /
    "trashcan_yolo_corrected" / "images" / "val"
)

image_path = next(IMAGE_DIR.glob("*"))

print("Testing image:", image_path.name)

model = RFDETRSmall.from_checkpoint(str(CHECKPOINT))

print("\nRunning prediction...", flush=True)

predictions = model.predict(
    str(image_path),
    threshold=0.25,
    include_source_image=False,
)

print("\nPrediction output type:", type(predictions))
print("Prediction output:", predictions)

print("\nAvailable attributes:")
print([name for name in dir(predictions) if not name.startswith("_")])
