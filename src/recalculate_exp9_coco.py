
import json
import csv

from pathlib import Path
from pycocotools.cocoeval import COCOeval

from evaluate_exp9_rfdetr import (
    IMAGE_DIR,
    OUTPUT_DIR,
    CLASS_NAMES,
    build_ground_truth,
)


def main():

    print("=" * 60)
    print("RF-DETR - COCO EVALUATION CORRECTION")
    print("=" * 60)

    image_paths = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    coco_gt, images = build_ground_truth(image_paths)

    prediction_file = OUTPUT_DIR / "predictions.json"

    with open(prediction_file, "r") as file:
        predictions = json.load(file)

    print("Predictions loaded:", len(predictions))

    coco_dt = coco_gt.loadRes(predictions)

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")

    # Standard COCO maximum detections.
    evaluator.params.maxDets = [1, 10, 100]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats
    precision = evaluator.eval["precision"]

    # Calculate per-class AP at maxDets=100.
    per_class = []

    for class_index, class_name in enumerate(CLASS_NAMES):

        values = precision[:, :, class_index, 0, -1]
        valid = values[values >= 0]

        ap = float(valid.mean()) if len(valid) else 0.0

        per_class.append({
            "class": class_name,
            "AP": ap,
        })

    results = {
        "model": "RF-DETR Small",
        "images": len(images),
        "ground_truth_annotations": len(coco_gt.dataset["annotations"]),
        "predictions": len(predictions),
        "max_detections_per_image": 100,
        "mAP50_95": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "mAR100": float(stats[6]),
        "per_class_AP": per_class,
    }

    with open(
        OUTPUT_DIR / "evaluation_summary.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    with open(
        OUTPUT_DIR / "per_class_metrics.csv", "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["class", "AP"],
        )

        writer.writeheader()
        writer.writerows(per_class)

    print("\nCORRECTED RESULTS")
    print("=" * 60)

    print(f"mAP50-95: {stats[0] * 100:.2f}%")
    print(f"mAP50:    {stats[1] * 100:.2f}%")
    print(f"mAP75:    {stats[2] * 100:.2f}%")
    print(f"mAR@100:  {stats[6] * 100:.2f}%")

    print("\nPer-class AP:")

    for item in per_class:
        print(
            f"{item['class']:25s}: "
            f"{item['AP'] * 100:.2f}%"
        )

    print("\nUpdated evaluation_summary.json and per_class_metrics.csv")


if __name__ == "__main__":
    main()
