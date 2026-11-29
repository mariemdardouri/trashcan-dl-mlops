
from pathlib import Path
import logging
import time

import cv2
import torch

from ultralytics import YOLO
from rfdetr import RFDETRSmall


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

YOLO_WEIGHTS = PROJECT_DIR / "models" / "best_yolo.pt"
RFDETR_WEIGHTS = PROJECT_DIR / "models" / "best_rfdetr.pth"

OUTPUT_DIR = PROJECT_DIR / "reports" / "predictions" / "api"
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

CONFIDENCE_THRESHOLD = 0.25

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================
# 2. MODEL VARIABLES
# ==========================================

yolo_model = None
rfdetr_predictor = None


# ==========================================
# 3. LOAD BOTH MODELS
# ==========================================

def load_models():

    global yolo_model, rfdetr_predictor

    if yolo_model is not None and rfdetr_predictor is not None:
        return

    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"YOLO weights not found: {YOLO_WEIGHTS}")

    if not RFDETR_WEIGHTS.exists():
        raise FileNotFoundError(
            f"RF-DETR weights not found: {RFDETR_WEIGHTS}"
        )

    logger.info("Loading YOLO11n Exp6...")

    yolo_model = YOLO(str(YOLO_WEIGHTS))

    logger.info("Loading RF-DETR Small Exp9...")

    rfdetr_model = RFDETRSmall.from_checkpoint(
        str(RFDETR_WEIGHTS)
    )

    rfdetr_predictor = rfdetr_model.inference(
        compile=False,
        batch_size=1
    )

    logger.info("Both models loaded successfully.")


# ==========================================
# 4. YOLO INFERENCE
# ==========================================

def predict_yolo(image_path):

    results = yolo_model.predict(
        source=str(image_path),
        imgsz=640,
        conf=CONFIDENCE_THRESHOLD,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False
    )

    result = results[0]

    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(box.conf.item()),
                "box": [
                    round(float(value), 2)
                    for value in box.xyxy[0].cpu().tolist()
                ]
            })

    return detections


# ==========================================
# 5. RF-DETR INFERENCE
# ==========================================

def predict_rfdetr(image_path):

    result = rfdetr_predictor.predict(
        str(image_path),
        threshold=CONFIDENCE_THRESHOLD
    )

    detections = []

    for index in range(len(result.xyxy)):

        class_id = int(result.class_id[index])

        detections.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": float(result.confidence[index]),
            "box": [
                round(float(value), 2)
                for value in result.xyxy[index].tolist()
            ]
        })

    return detections


# ==========================================
# 6. DRAW DETECTIONS
# ==========================================

def draw_detections(image_path, detections, output_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    for detection in detections:

        x1, y1, x2, y2 = [
            int(value) for value in detection["box"]
        ]

        label = (
            f"{detection['class_name']} "
            f"{detection['confidence']:.2f}"
        )

        color = (0, 255, 0)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise RuntimeError("Could not save annotated image.")



# ==========================================
# 7. AUTOMATIC MODEL SELECTION + METRICS
# ==========================================

def run_detection(image_path):

    load_models()

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    logger.info("")
    logger.info("=" * 55)
    logger.info("          TRASHCAN - DETECTION STARTED")
    logger.info("=" * 55)

    logger.info("Image: %s", image_path.name)

    # Measure inference time
    start_time = time.perf_counter()

    # --------------------------------------
    # 1. Try RF-DETR first
    # --------------------------------------

    logger.info("Running RF-DETR Small Exp9...")

    rfdetr_detections = predict_rfdetr(image_path)

    fallback_used = False

    if rfdetr_detections:

        selected_model = "RF-DETR Small Exp9"
        detections = rfdetr_detections

    else:

        logger.info(
            "RF-DETR returned no detections. "
            "Running YOLO11n Exp6 fallback..."
        )

        yolo_detections = predict_yolo(image_path)

        selected_model = "YOLO11n Exp6"
        detections = yolo_detections
        fallback_used = True

    inference_time = time.perf_counter() - start_time

    # --------------------------------------
    # 2. Calculate detection metrics
    # --------------------------------------

    detection_count = len(detections)

    if detection_count > 0:

        average_confidence = (
            sum(d["confidence"] for d in detections)
            / detection_count
        )

        average_confidence_percent = average_confidence * 100

    else:

        average_confidence_percent = 0.0

    # --------------------------------------
    # 3. Display results in backend logs
    # --------------------------------------

    logger.info("")
    logger.info("=" * 55)
    logger.info("             DETECTION RESULTS")
    logger.info("=" * 55)

    logger.info("Image: %s", image_path.name)
    logger.info("Selected Model: %s", selected_model)
    logger.info("YOLO Fallback Used: %s", fallback_used)

    logger.info("Inference Time: %.3f seconds", inference_time)
    logger.info("Total Detections: %d", detection_count)

    logger.info(
        "Average Confidence: %.2f%%",
        average_confidence_percent
    )

    logger.info("-" * 55)

    if detections:

        logger.info("DETECTED OBJECTS:")

        for index, detection in enumerate(detections, start=1):

            confidence_percent = detection["confidence"] * 100

            logger.info(
                "%d. %s | Confidence: %.2f%%",
                index,
                detection["class_name"],
                confidence_percent
            )

    else:

        logger.info("No objects detected.")

    logger.info("=" * 55)
    logger.info("")

    # --------------------------------------
    # 4. Save annotated image
    # --------------------------------------

    output_path = OUTPUT_DIR / f"{image_path.stem}_result.jpg"

    draw_detections(
        image_path,
        detections,
        output_path
    )

    return {
        "image": image_path.name,
        "selected_model": selected_model,
        "fallback_used": fallback_used,
        "detection_count": detection_count,
        "detections": detections,
        "annotated_image": str(output_path)
    }
