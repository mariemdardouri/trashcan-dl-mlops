
from pathlib import Path
import cv2
import csv
import random
import numpy as np
import torch

from ultralytics import YOLO
from rfdetr import RFDETRSmall


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_DIR / "data" / "processed" / "trashcan_yolo_corrected"

IMAGE_DIR = DATASET_DIR / "images" / "val"
LABEL_DIR = DATASET_DIR / "labels" / "val"

YOLO_WEIGHTS = PROJECT_DIR / "models" / "best_yolo.pt"
RFDETR_WEIGHTS = PROJECT_DIR / "models" / "best_rfdetr.pth"

OUTPUT_DIR = PROJECT_DIR / "reports" / "predictions" / "qualitative_comparison"

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.5
NUMBER_OF_IMAGES = 20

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


# ==========================================
# 2. SELECT DIVERSE VALIDATION IMAGES
# ==========================================

def select_images():

    selected = []

    class_images = {i: [] for i in range(len(CLASS_NAMES))}

    for label_path in LABEL_DIR.glob("*.txt"):

        lines = label_path.read_text().splitlines()

        for line in lines:

            values = line.split()

            if len(values) < 5:
                continue

            class_id = int(float(values[0]))

            if class_id in class_images:
                class_images[class_id].append(label_path.stem)

    random.seed(42)

    # Select up to two images for each class
    for class_id in class_images:

        candidates = list(set(class_images[class_id]))
        random.shuffle(candidates)

        for image_name in candidates[:2]:

            if image_name not in selected:
                selected.append(image_name)

    # Add negative images if there is room
    negative_images = []

    for image_path in IMAGE_DIR.glob("*"):

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists() or not label_path.read_text().strip():
            negative_images.append(image_path.stem)

    random.shuffle(negative_images)

    for image_name in negative_images:

        if len(selected) >= NUMBER_OF_IMAGES:
            break

        if image_name not in selected:
            selected.append(image_name)

    return selected[:NUMBER_OF_IMAGES]


# ==========================================
# 3. LOAD GROUND TRUTH
# ==========================================

def load_ground_truth(label_path, image_width, image_height):

    ground_truth = []

    if not label_path.exists():
        return ground_truth

    for line in label_path.read_text().splitlines():

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(float(values[0]))

        x_center = float(values[1]) * image_width
        y_center = float(values[2]) * image_height

        width = float(values[3]) * image_width
        height = float(values[4]) * image_height

        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2

        ground_truth.append({
            "class_id": class_id,
            "box": [x1, y1, x2, y2]
        })

    return ground_truth


# ==========================================
# 4. CALCULATE IOU
# ==========================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0

    return intersection / union


# ==========================================
# 5. MATCH PREDICTIONS WITH GROUND TRUTH
# ==========================================

def match_predictions(ground_truth, predictions):

    used_predictions = set()

    matches = []

    for gt_index, gt in enumerate(ground_truth):

        best_iou = 0
        best_prediction = None
        best_index = None

        for pred_index, pred in enumerate(predictions):

            if pred_index in used_predictions:
                continue

            if gt["class_id"] != pred["class_id"]:
                continue

            iou = calculate_iou(gt["box"], pred["box"])

            if iou > best_iou:
                best_iou = iou
                best_prediction = pred
                best_index = pred_index

        if best_prediction is not None and best_iou >= IOU_THRESHOLD:

            used_predictions.add(best_index)

            matches.append({
                "gt_index": gt_index,
                "pred_index": best_index,
                "iou": best_iou
            })

    true_positives = len(matches)
    false_negatives = len(ground_truth) - true_positives
    false_positives = len(predictions) - true_positives

    return matches, true_positives, false_positives, false_negatives


# ==========================================
# 6. DRAW RESULTS
# ==========================================

def draw_box(image, box, color, label):

    x1, y1, x2, y2 = [int(value) for value in box]

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1
    )


def create_visualization(image, ground_truth, predictions, matches):

    output = image.copy()

    matched_gt = set()
    matched_predictions = set()

    for match in matches:

        matched_gt.add(match["gt_index"])
        matched_predictions.add(match["pred_index"])

    # Ground truth: blue
    for gt in ground_truth:

        draw_box(
            output,
            gt["box"],
            (255, 0, 0),
            f"GT: {CLASS_NAMES[gt['class_id']]}"
        )

    # Correct predictions: green
    # False positives: red
    for index, pred in enumerate(predictions):

        color = (0, 255, 0) if index in matched_predictions else (0, 0, 255)

        label = (
            f"{CLASS_NAMES[pred['class_id']]} "
            f"{pred['confidence']:.2f}"
        )

        draw_box(output, pred["box"], color, label)

    return output


# ==========================================
# 7. MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    yolo_output = OUTPUT_DIR / "yolo"
    rfdetr_output = OUTPUT_DIR / "rfdetr"

    yolo_output.mkdir(exist_ok=True)
    rfdetr_output.mkdir(exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Loading YOLO...")
    yolo_model = YOLO(str(YOLO_WEIGHTS))

    print("Loading RF-DETR...")
    rfdetr_model = RFDETRSmall.from_checkpoint(str(RFDETR_WEIGHTS))
    rfdetr_predictor = rfdetr_model.inference(
        compile=False,
        batch_size=1
    )

    image_names = select_images()

    print(f"\nSelected images: {len(image_names)}")

    csv_path = OUTPUT_DIR / "comparison_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "image",
            "model",
            "ground_truth",
            "predictions",
            "TP",
            "FP",
            "FN"
        ])

        for image_name in image_names:

            image_path = IMAGE_DIR / f"{image_name}.jpg"
            label_path = LABEL_DIR / f"{image_name}.txt"

            if not image_path.exists():
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]

            ground_truth = load_ground_truth(
                label_path,
                width,
                height
            )

            # YOLO predictions
            yolo_result = yolo_model.predict(
                source=str(image_path),
                imgsz=640,
                conf=CONFIDENCE,
                device=device,
                verbose=False
            )[0]

            yolo_predictions = []

            if yolo_result.boxes is not None:

                for box in yolo_result.boxes:

                    yolo_predictions.append({
                        "class_id": int(box.cls.item()),
                        "confidence": float(box.conf.item()),
                        "box": box.xyxy[0].cpu().numpy().tolist()
                    })

            # RF-DETR predictions
            rfdetr_result = rfdetr_predictor.predict(
                str(image_path),
                threshold=CONFIDENCE
            )

            rfdetr_predictions = []

            for index in range(len(rfdetr_result.xyxy)):

                rfdetr_predictions.append({
                    "class_id": int(rfdetr_result.class_id[index]),
                    "confidence": float(rfdetr_result.confidence[index]),
                    "box": rfdetr_result.xyxy[index].tolist()
                })

            # Evaluate each model
            models = [
                ("YOLO", yolo_predictions, yolo_output),
                ("RF-DETR", rfdetr_predictions, rfdetr_output)
            ]

            for model_name, predictions, output_folder in models:

                matches, tp, fp, fn = match_predictions(
                    ground_truth,
                    predictions
                )

                visualization = create_visualization(
                    image,
                    ground_truth,
                    predictions,
                    matches
                )

                cv2.imwrite(
                    str(output_folder / f"{image_name}.jpg"),
                    visualization
                )

                writer.writerow([
                    image_name,
                    model_name,
                    len(ground_truth),
                    len(predictions),
                    tp,
                    fp,
                    fn
                ])

                print(
                    f"{image_name} | {model_name} | "
                    f"TP={tp}, FP={fp}, FN={fn}"
                )

    print("\nQualitative evaluation completed.")
    print(f"Results saved in: {OUTPUT_DIR}")
    print(f"CSV file: {csv_path}")


if __name__ == "__main__":
    main()
