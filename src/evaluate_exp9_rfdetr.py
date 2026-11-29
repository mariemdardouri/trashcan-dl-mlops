
from pathlib import Path
import json
import csv

import numpy as np
from PIL import Image
from rfdetr import RFDETRSmall
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_DIR / "data" / "processed" / "trashcan_yolo_corrected"
)

IMAGE_DIR = DATASET_DIR / "images" / "val"
LABEL_DIR = DATASET_DIR / "labels" / "val"

CHECKPOINT = (
    PROJECT_DIR
    / "runs"
    / "rfdetr"
    / "exp9_rfdetr_small_workers2"
    / "checkpoint_best_ema.pth"
)

OUTPUT_DIR = PROJECT_DIR / "runs" / "evaluation" / "exp9_rfdetr"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

CONFIDENCE_THRESHOLD = 0.001
MAX_DETECTIONS = 300


# ============================================================
# BUILD COCO GROUND TRUTH FROM YOLO LABELS
# ============================================================

def build_ground_truth(image_paths):

    images = []
    annotations = []

    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):

        with Image.open(image_path) as image:
            width, height = image.size

        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height,
        })

        label_path = LABEL_DIR / (image_path.stem + ".txt")

        if not label_path.exists():
            continue

        with open(label_path, "r") as file:

            for line in file:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                class_id = int(values[0])

                if class_id < 0 or class_id >= len(CLASS_NAMES):
                    continue

                center_x = float(values[1]) * width
                center_y = float(values[2]) * height
                box_width = float(values[3]) * width
                box_height = float(values[4]) * height

                x_min = max(0, center_x - box_width / 2)
                y_min = max(0, center_y - box_height / 2)
                x_max = min(width, center_x + box_width / 2)
                y_max = min(height, center_y + box_height / 2)

                final_width = x_max - x_min
                final_height = y_max - y_min

                if final_width <= 0 or final_height <= 0:
                    continue

                annotations.append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "bbox": [
                        x_min,
                        y_min,
                        final_width,
                        final_height,
                    ],
                    "area": final_width * final_height,
                    "iscrowd": 0,
                })

                annotation_id += 1

    categories = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        categories.append({
            "id": class_id + 1,
            "name": class_name,
            "supercategory": "trash",
        })

    coco_gt = COCO()

    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    coco_gt.createIndex()

    print("Ground-truth images:", len(images))
    print("Ground-truth annotations:", len(annotations))

    return coco_gt, images


# ============================================================
# RUN RF-DETR PREDICTIONS
# ============================================================

def generate_predictions(predictor, images):

    predictions = []

    for index, image_info in enumerate(images):

        image_path = IMAGE_DIR / image_info["file_name"]

        detections = predictor.predict(
            str(image_path),
            threshold=CONFIDENCE_THRESHOLD,
            include_source_image=False,
        )

        if detections is None or len(detections) == 0:
            continue

        boxes = detections.xyxy
        scores = detections.confidence
        class_ids = detections.class_id

        width = image_info["width"]
        height = image_info["height"]

        for box, score, class_id in zip(boxes, scores, class_ids):

            class_id = int(class_id)

            if class_id < 0 or class_id >= len(CLASS_NAMES):
                continue

            x_min, y_min, x_max, y_max = box

            x_min = float(np.clip(x_min, 0, width))
            y_min = float(np.clip(y_min, 0, height))
            x_max = float(np.clip(x_max, 0, width))
            y_max = float(np.clip(y_max, 0, height))

            box_width = x_max - x_min
            box_height = y_max - y_min

            if box_width <= 0 or box_height <= 0:
                continue

            predictions.append({
                "image_id": image_info["id"],
                "category_id": class_id + 1,
                "bbox": [
                    x_min,
                    y_min,
                    box_width,
                    box_height,
                ],
                "score": float(score),
            })

        if (index + 1) % 50 == 0:
            print(
                f"Processed {index + 1}/{len(images)} images "
                f"| Predictions: {len(predictions)}",
                flush=True,
            )

    return predictions


# ============================================================
# COCO EVALUATION
# ============================================================

def evaluate_predictions(coco_gt, predictions):

    if not predictions:
        raise RuntimeError("No predictions generated!")

    prediction_file = OUTPUT_DIR / "predictions.json"

    with open(prediction_file, "w") as file:
        json.dump(predictions, file)

    coco_dt = coco_gt.loadRes(str(prediction_file))

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")

    # Match the maximum number of detections returned by RF-DETR.
    evaluator.params.maxDets = [1, 10, MAX_DETECTIONS]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    precision = evaluator.eval["precision"]

    # Precision dimensions:
    # IoU threshold, recall threshold, class, area range, max detections

    class_results = []

    for class_index, class_name in enumerate(CLASS_NAMES):

        class_precision = precision[:, :, class_index, 0, -1]

        valid_values = class_precision[class_precision >= 0]

        if len(valid_values) > 0:
            class_ap = float(np.mean(valid_values))
        else:
            class_ap = 0.0

        class_results.append({
            "class": class_name,
            "AP": class_ap,
        })

    stats = evaluator.stats

    results = {
        "model": "RF-DETR Small",
        "checkpoint": str(CHECKPOINT),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "max_detections": MAX_DETECTIONS,
        "images": len(coco_gt.dataset["images"]),
        "ground_truth_annotations": len(coco_gt.dataset["annotations"]),
        "predictions": len(predictions),
        "mAP50_95": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "mAR300": float(stats[6]),
        "per_class_AP": class_results,
    }

    summary_file = OUTPUT_DIR / "evaluation_summary.json"

    with open(summary_file, "w") as file:
        json.dump(results, file, indent=4)

    csv_file = OUTPUT_DIR / "per_class_metrics.csv"

    with open(csv_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["class", "AP"],
        )

        writer.writeheader()
        writer.writerows(class_results)

    print("\n" + "=" * 60)
    print("RF-DETR EXPERIMENT 9 - EVALUATION RESULTS")
    print("=" * 60)

    print(f"mAP50-95 : {stats[0] * 100:.2f}%")
    print(f"mAP50    : {stats[1] * 100:.2f}%")
    print(f"mAP75    : {stats[2] * 100:.2f}%")
    print(f"mAR@300  : {stats[6] * 100:.2f}%")

    print("\nPer-class AP:")

    for result in class_results:
        print(
            f"{result['class']:25s}: "
            f"{result['AP'] * 100:.2f}%"
        )

    print("\nSaved results:")
    print(summary_file)
    print(csv_file)
    print(prediction_file)

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("TRASHCAN - EXPERIMENT 9: RF-DETR EVALUATION")
    print("=" * 60)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Validation images not found: {IMAGE_DIR}")

    image_paths = sorted([
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    print("Validation images:", len(image_paths))
    print("Checkpoint:", CHECKPOINT)

    print("\nBuilding ground truth...")

    coco_gt, images = build_ground_truth(image_paths)

    print("\nLoading RF-DETR checkpoint...")

    model = RFDETRSmall.from_checkpoint(str(CHECKPOINT))

    predictor = model.inference(
        compile=False,
        batch_size=1,
    )

    print("\nGenerating predictions...", flush=True)

    predictions = generate_predictions(predictor, images)

    print("\nTotal predictions:", len(predictions))

    print("\nEvaluating with COCO metrics...")

    evaluate_predictions(coco_gt, predictions)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
