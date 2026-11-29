
from pathlib import Path
import gc

import torch
import cv2
import numpy as np

from PIL import Image
from ultralytics import YOLO
from rfdetr import RFDETRSmall


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_DIR / "data" / "processed" / "trashcan_yolo_corrected"
)

IMAGE_DIR = DATASET_DIR / "images" / "val"

YOLO_CHECKPOINT = PROJECT_DIR / "models" / "best_yolo.pt"
RFDETR_CHECKPOINT = PROJECT_DIR / "models" / "best_rfdetr.pth"

OUTPUT_DIR = PROJECT_DIR / "reports" / "predictions"

YOLO_OUTPUT = OUTPUT_DIR / "yolo"
RFDETR_OUTPUT = OUTPUT_DIR / "rfdetr"

CLASS_NAMES = [
    "trash_etc",
    "trash_plastic",
    "trash_metal",
    "trash_wood",
    "trash_fabric",
    "trash_fishing_gear",
    "trash_paper",
    "trash_rubber",
]

CONFIDENCE_THRESHOLD = 0.25
NUMBER_OF_IMAGES = 20

YOLO_IMAGE_SIZE = 640


# ============================================================
# VALIDATION
# ============================================================

def check_paths():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    if not YOLO_CHECKPOINT.exists():
        raise FileNotFoundError(f"YOLO checkpoint not found: {YOLO_CHECKPOINT}")

    if not RFDETR_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"RF-DETR checkpoint not found: {RFDETR_CHECKPOINT}"
        )

    YOLO_OUTPUT.mkdir(parents=True, exist_ok=True)
    RFDETR_OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMAGE SELECTION
# ============================================================

def get_images():

    image_paths = sorted([
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_paths:
        raise RuntimeError("No validation images found!")

    selected_images = image_paths[:NUMBER_OF_IMAGES]

    print(f"Total validation images: {len(image_paths)}")
    print(f"Selected images: {len(selected_images)}")

    return selected_images


# ============================================================
# YOLO PREDICTIONS
# ============================================================

def evaluate_yolo(image_paths):

    print("\nLoading YOLO11n...")

    model = YOLO(str(YOLO_CHECKPOINT))

    total_detections = 0

    print("\nGenerating YOLO predictions...")

    for index, image_path in enumerate(image_paths):

        results = model.predict(
            source=str(image_path),
            imgsz=YOLO_IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )

        result = results[0]

        annotated_image = result.plot()

        output_path = YOLO_OUTPUT / image_path.name

        cv2.imwrite(str(output_path), annotated_image)

        if result.boxes is not None:
            total_detections += len(result.boxes)

        if (index + 1) % 5 == 0:
            print(f"YOLO: {index + 1}/{len(image_paths)} images")

    print(f"YOLO total detections: {total_detections}")

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# RF-DETR PREDICTIONS
# ============================================================

def evaluate_rfdetr(image_paths):

    print("\nLoading RF-DETR Small...")

    model = RFDETRSmall.from_checkpoint(str(RFDETR_CHECKPOINT))

    predictor = model.inference(
        compile=False,
        batch_size=1,
    )

    total_detections = 0

    print("\nGenerating RF-DETR predictions...")

    for index, image_path in enumerate(image_paths):

        detections = predictor.predict(
            str(image_path),
            threshold=CONFIDENCE_THRESHOLD,
        )

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Warning: Could not read {image_path}")
            continue

        if detections is not None and len(detections) > 0:

            boxes = detections.xyxy
            scores = detections.confidence
            class_ids = detections.class_id

            for box, score, class_id in zip(boxes, scores, class_ids):

                class_id = int(class_id)

                if class_id < 0 or class_id >= len(CLASS_NAMES):
                    continue

                x1, y1, x2, y2 = map(int, box)

                height, width = image.shape[:2]

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                if x2 <= x1 or y2 <= y1:
                    continue

                class_name = CLASS_NAMES[class_id]

                label = f"{class_name} {float(score):.2f}"

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

                total_detections += 1

        output_path = RFDETR_OUTPUT / image_path.name

        cv2.imwrite(str(output_path), image)

        if (index + 1) % 5 == 0:
            print(f"RF-DETR: {index + 1}/{len(image_paths)} images")

    print(f"RF-DETR total detections: {total_detections}")

    del predictor
    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("TRASHCAN - QUALITATIVE MODEL EVALUATION")
    print("=" * 60)

    check_paths()

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Device: CPU")

    image_paths = get_images()

    evaluate_yolo(image_paths)

    evaluate_rfdetr(image_paths)

    print("\n" + "=" * 60)
    print("QUALITATIVE EVALUATION COMPLETED")
    print("=" * 60)

    print("\nYOLO images:", YOLO_OUTPUT)
    print("RF-DETR images:", RFDETR_OUTPUT)


if __name__ == "__main__":
    main()
