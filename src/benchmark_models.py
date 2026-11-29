
from pathlib import Path
import json
import time
import gc

import torch
from ultralytics import YOLO
from rfdetr import RFDETRSmall

from evaluate_exp9_rfdetr import IMAGE_DIR


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

YOLO_WEIGHTS = (
    PROJECT_DIR
    / "runs/detect/trashcan_yolo11n_exp6_combined/weights/best.pt"
)

RFDETR_WEIGHTS = (
    PROJECT_DIR
    / "runs/rfdetr/exp9_rfdetr_small_workers2/checkpoint_best_ema.pth"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "runs/evaluation/model_benchmark.json"
)

NUMBER_OF_IMAGES = 100
WARMUP_IMAGES = 5

CONFIDENCE = 0.001


# ============================================================
# BENCHMARK FUNCTION
# ============================================================

def benchmark_model(name, model, predict_function, image_paths):

    print("\n" + "=" * 60)
    print("BENCHMARK:", name)
    print("=" * 60)

    # Warm-up
    print("Warming up...")

    for path in image_paths[:WARMUP_IMAGES]:
        predict_function(model, str(path))

    torch.cuda.synchronize()

    # Record memory after model loading and warm-up
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()

    baseline_memory = torch.cuda.memory_allocated()

    # Measure inference time
    print("Measuring inference speed...")

    start = time.perf_counter()

    for index, path in enumerate(image_paths):

        predict_function(model, str(path))

        if (index + 1) % 20 == 0:
            print(
                f"Processed {index + 1}/{len(image_paths)} images"
            )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = torch.cuda.max_memory_allocated()

    average_time = elapsed / len(image_paths)
    images_per_second = len(image_paths) / elapsed

    result = {
        "model": name,
        "images_tested": len(image_paths),
        "total_time_seconds": round(elapsed, 3),
        "average_inference_ms": round(average_time * 1000, 2),
        "images_per_second": round(images_per_second, 2),
        "baseline_gpu_memory_mb": round(
            baseline_memory / (1024 ** 2), 2
        ),
        "peak_gpu_memory_mb": round(
            peak_memory / (1024 ** 2), 2
        ),
        "additional_peak_memory_mb": round(
            (peak_memory - baseline_memory) / (1024 ** 2), 2
        ),
    }

    print("\nResults:")
    for key, value in result.items():
        print(f"{key}: {value}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# PREDICTION FUNCTIONS
# ============================================================

def predict_yolo(model, image_path):

    model.predict(
        source=image_path,
        imgsz=640,
        conf=CONFIDENCE,
        max_det=300,
        device=0,
        half=True,
        verbose=False,
    )


def predict_rfdetr(predictor, image_path):

    predictor.predict(
        image_path,
        threshold=CONFIDENCE,
    )

# ============================================================
# MAIN
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))

    image_paths = sorted([
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    image_paths = image_paths[:NUMBER_OF_IMAGES]

    if len(image_paths) <= WARMUP_IMAGES:
        raise RuntimeError("Not enough validation images!")

    print("Images selected:", len(image_paths))

    results = []

    # --------------------------------------------------------
    # YOLO11n Exp6
    # --------------------------------------------------------

    print("\nLoading YOLO11n Exp6...")

    yolo_model = YOLO(str(YOLO_WEIGHTS))

    yolo_results = benchmark_model(
        "YOLO11n Exp6",
        yolo_model,
        predict_yolo,
        image_paths,
    )

    results.append(yolo_results)

    del yolo_model
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # RF-DETR Small Exp9
    # --------------------------------------------------------

    print("\nLoading RF-DETR Small Exp9...")

    rfdetr_model = RFDETRSmall.from_checkpoint(
        str(RFDETR_WEIGHTS)
    )

    rfdetr_predictor = rfdetr_model.inference(
        compile=False,
        batch_size=1,
    )

    rfdetr_results = benchmark_model(
        "RF-DETR Small Exp9",
        rfdetr_predictor,
        predict_rfdetr,
        image_paths,
    )

    results.append(rfdetr_results)

    del rfdetr_predictor
    del rfdetr_model
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL INFERENCE BENCHMARK")
    print("=" * 60)

    for result in results:
        print("\n", result["model"])
        print(
            "Average inference:",
            result["average_inference_ms"],
            "ms/image",
        )
        print(
            "Images per second:",
            result["images_per_second"],
        )
        print(
            "Peak GPU memory:",
            result["peak_gpu_memory_mb"],
            "MB",
        )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
