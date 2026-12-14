
from pathlib import Path
import sys
import json

PROJECT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_DIR))

from api.inference import run_detection


IMAGE_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "trashcan_yolo_corrected"
    / "images"
    / "val"
)

# Select one existing validation image
image_path = next(IMAGE_DIR.glob("*.jpg"))

print("Testing image:", image_path.name)

result = run_detection(image_path)

print("\nDETECTION RESULTS")
print(json.dumps(result, indent=4))

print("\nAnnotated image:")
print(result["annotated_image"])
