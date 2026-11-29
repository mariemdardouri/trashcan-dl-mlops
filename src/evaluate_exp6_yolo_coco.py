
from pathlib import Path
import json
import csv
import gc

import numpy as np
import torch
from ultralytics import YOLO
from pycocotools.cocoeval import COCOeval

from evaluate_exp9_rfdetr import (
    IMAGE_DIR,
    CLASS_NAMES,
    build_ground_truth,
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

WEIGHTS = (
    PROJECT_DIR
    / "runs"
    / "detect"
    / "trashcan_yolo11n_exp6_combined"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "runs"
    / "evaluation"
    / "exp6_yolo_coco"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.001
MAX_DETECTIONS = 300
COCO_MAX_DETECTIONS = 100


# ============================================================
# GENERATE YOLO PREDICTIONS
# ============================================================

def generate_predictions(model, image_paths, images):

    image_info_by_name = {
        info["file_name"]: info
        for info in images
    }

    predictions = []

    # Release unused memory before inference
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        max_det=MAX_DETECTIONS,
        device=0,
        batch=1,
        stream=True,
        half=True,
        workers=0,
        verbose=False,
    )

    for index, result in enumerate(results, start=1):

        image_name = Path(result.path).name
        image_info = image_info_by_name[image_name]

        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:

            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy()

            width = image_info["width"]
            height = image_info["height"]

            for box, score, class_id in zip(
                xyxy, scores, class_ids
            ):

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

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(image_paths)} images "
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

    evaluator.params.maxDets = [
        1,
        10,
        COCO_MAX_DETECTIONS,
    ]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats
    precision = evaluator.eval["precision"]
    recall = evaluator.eval["recall"]

    # --------------------------------------------------------
    # Correct mAR@100 calculation
    # --------------------------------------------------------

    recall_values = recall[:, :, 0, -1]
    valid_recall = recall_values[recall_values >= 0]

    mar100 = (
        float(valid_recall.mean())
        if len(valid_recall) > 0
        else 0.0
    )

    # --------------------------------------------------------
    # Per-class AP
    # --------------------------------------------------------

    per_class = []

    for class_index, class_name in enumerate(CLASS_NAMES):

        values = precision[:, :, class_index, 0, -1]
        valid = values[values >= 0]

        ap = float(valid.mean()) if len(valid) else 0.0

        per_class.append({
            "class": class_name,
            "AP": ap,
        })

    # --------------------------------------------------------
    # Save evaluation results
    # --------------------------------------------------------

    results = {
        "model": "YOLO11n Exp6",
        "weights": str(WEIGHTS),
        "image_size": IMAGE_SIZE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "max_detections": COCO_MAX_DETECTIONS,
        "images": len(coco_gt.dataset["images"]),
        "ground_truth_annotations": len(
            coco_gt.dataset["annotations"]
        ),
        "predictions": len(predictions),
        "mAP50_95": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "mAR100": mar100,
        "per_class_AP": per_class,
    }

    with open(
        OUTPUT_DIR / "evaluation_summary.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    with open(
        OUTPUT_DIR / "per_class_metrics.csv",
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["class", "AP"],
        )

        writer.writeheader()
        writer.writerows(per_class)

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("YOLO11n EXP6 - COCO EVALUATION RESULTS")
    print("=" * 60)

    print(f"mAP50-95: {stats[0] * 100:.2f}%")
    print(f"mAP50:    {stats[1] * 100:.2f}%")
    print(f"mAP75:    {stats[2] * 100:.2f}%")
    print(f"mAR@100:  {mar100 * 100:.2f}%")

    print("\nPer-class AP:")

    for item in per_class:
        print(
            f"{item['class']:25s}: "
            f"{item['AP'] * 100:.2f}%"
        )

    print("\nResults saved in:", OUTPUT_DIR)

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("TRASHCAN - YOLO11n EXP6 COCO EVALUATION")
    print("=" * 60)

    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"YOLO checkpoint not found: {WEIGHTS}"
        )

    image_paths = sorted([
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    print("Validation images:", len(image_paths))
    print("YOLO weights:", WEIGHTS)

    print("\nBuilding ground truth...")

    coco_gt, images = build_ground_truth(image_paths)

    print("\nLoading YOLO11n Exp6...")

    model = YOLO(str(WEIGHTS))

    print("\nGenerating predictions...", flush=True)

    predictions = generate_predictions(
        model,
        image_paths,
        images,
    )

    print("\nTotal predictions:", len(predictions))

    print("\nEvaluating with COCO metrics...")

    evaluate_predictions(coco_gt, predictions)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
