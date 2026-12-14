import json
import os
from pathlib import Path

import mlflow
from prefect import flow, task

ROOT = Path(__file__).resolve().parents[1]


MODELS = [
    {
        "run_name": "YOLO11n_Exp6",
        "model_name": "YOLO11n",
        "checkpoint": "runs/detect/trashcan_yolo11n_exp6_combined/weights/best.pt",
        "training_metrics": "runs/detect/trashcan_yolo11n_exp6_combined/results.csv",
        "evaluation_summary": "runs/evaluation/exp6_yolo_coco/evaluation_summary.json",
        "per_class_metrics": "runs/evaluation/exp6_yolo_coco/per_class_metrics.csv",
        "training_experiment": "Exp6 Combined",
    },
    {
        "run_name": "RF-DETR_Small_Exp9",
        "model_name": "RF-DETR Small",
        "checkpoint": "runs/rfdetr/exp9_rfdetr_small_workers2/checkpoint_best_ema.pth",
        "training_metrics": "runs/rfdetr/exp9_rfdetr_small_workers2/metrics.csv",
        "evaluation_summary": "runs/evaluation/exp9_rfdetr/evaluation_summary.json",
        "per_class_metrics": "runs/evaluation/exp9_rfdetr/per_class_metrics.csv",
        "training_experiment": "Exp9 Small",
    },
]


@task(retries=2, retry_delay_seconds=5)
def validate_artifacts(model):
    paths = {
        key: ROOT / model[key]
        for key in (
            "checkpoint",
            "training_metrics",
            "evaluation_summary",
            "per_class_metrics",
        )
    }

    missing = [str(path) for path in paths.values() if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Missing project artifacts:\n" + "\n".join(missing)
        )

    with paths["evaluation_summary"].open(
        "r", encoding="utf-8"
    ) as file:
        results = json.load(file)

    required_metrics = ("mAP50_95", "mAP50", "mAP75", "mAR100")
    missing_metrics = [
        metric for metric in required_metrics if metric not in results
    ]

    if missing_metrics:
        raise ValueError(
            f"Missing evaluation metrics for {model['model_name']}: "
            f"{missing_metrics}"
        )

    print(f"Validated artifacts: {model['model_name']}")
    return results


@task(retries=2, retry_delay_seconds=10)
def log_model_to_mlflow(model, results):
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "databricks")
    )
    mlflow.set_experiment("/Shared/TrashCAN-Mariem-Model-Comparison")

    paths = {
        key: ROOT / model[key]
        for key in (
            "checkpoint",
            "training_metrics",
            "evaluation_summary",
            "per_class_metrics",
        )
    }

    with mlflow.start_run(run_name=model["run_name"]):
        mlflow.log_params({
            "model_name": model["model_name"],
            "training_experiment": model["training_experiment"],
            "image_size": results.get("image_size", 640),
            "confidence_threshold": results.get(
                "confidence_threshold", 0.001
            ),
            "max_detections": results.get(
                "max_detections",
                results.get("max_detections_per_image", 100),
            ),
        })

        mlflow.log_metrics({
            "mAP50_95_percent": results["mAP50_95"] * 100,
            "mAP50_percent": results["mAP50"] * 100,
            "mAP75_percent": results["mAP75"] * 100,
            "mAR100_percent": results["mAR100"] * 100,
        })

        mlflow.set_tags({
            "model_family": model["model_name"],
            "evaluation": "COCO",
            "dataset": "TrashCAN 1.0",
            "status": "evaluated",
            "orchestrator": "Prefect",
        })

        mlflow.log_artifact(
            str(paths["checkpoint"]), artifact_path="model_weights"
        )
        mlflow.log_artifact(
            str(paths["training_metrics"]), artifact_path="training"
        )
        mlflow.log_artifact(
            str(paths["evaluation_summary"]), artifact_path="evaluation"
        )
        mlflow.log_artifact(
            str(paths["per_class_metrics"]), artifact_path="evaluation"
        )

    print(f"Logged to MLflow: {model['model_name']}")


@flow(name="TrashCan-MLOps-Pipeline")
def trashcan_pipeline():
    for model in MODELS:
        results = validate_artifacts(model)
        log_model_to_mlflow(model, results)


if __name__ == "__main__":
    trashcan_pipeline()

