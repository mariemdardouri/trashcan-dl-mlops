
from pathlib import Path
import json

import mlflow
import mlflow.pyfunc
import pandas as pd

from mlflow.models.signature import ModelSignature
from mlflow.types import Schema, ColSpec
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]

RFDETR_CHECKPOINT = (
    ROOT / "runs" / "rfdetr" /
    "exp9_rfdetr_small_workers2" / "checkpoint_best_ema.pth"
)

YOLO_CHECKPOINT = (
    ROOT / "runs" / "detect" /
    "trashcan_yolo11n_exp6_combined" /
    "weights" / "best.pt"
)

EXPERIMENT = "/Shared/TrashCAN-Mariem-Model-Comparison"

RFDETR_NAME = "workspace.default.trashcan_rfdetr_small"
YOLO_NAME = "workspace.default.trashcan_yolo11n"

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


class TrashCanModel(mlflow.pyfunc.PythonModel):

    def __init__(self, model_type):
        self.model_type = model_type

    def load_context(self, context):

        checkpoint = context.artifacts["checkpoint"]

        if self.model_type == "rfdetr":

            from rfdetr import RFDETRSmall

            native_model = RFDETRSmall.from_checkpoint(checkpoint)

            self.model = native_model.inference(
                compile=False,
                batch_size=1
            )

        elif self.model_type == "yolo":

            from ultralytics import YOLO

            self.model = YOLO(checkpoint)

        else:
            raise ValueError("Unknown model type")

    def predict(self, context, model_input, params=None):

        results = []

        for _, row in model_input.iterrows():

            image_path = str(row["image_path"])

            if not Path(image_path).is_file():
                raise FileNotFoundError(image_path)

            detections = []

            if self.model_type == "rfdetr":

                prediction = self.model.predict(
                    image_path,
                    threshold=0.25
                )

                for i in range(len(prediction.xyxy)):

                    class_id = int(prediction.class_id[i])

                    detections.append({
                        "class_id": class_id,
                        "class_name": (
                            CLASS_NAMES[class_id]
                            if 0 <= class_id < len(CLASS_NAMES)
                            else str(class_id)
                        ),
                        "confidence": float(prediction.confidence[i]),
                        "box": [
                            round(float(v), 2)
                            for v in prediction.xyxy[i].tolist()
                        ]
                    })

            else:

                prediction = self.model.predict(
                    source=image_path,
                    imgsz=640,
                    conf=0.25,
                    device="cpu",
                    verbose=False
                )

                result = prediction[0]

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls.item())

                        detections.append({
                            "class_id": class_id,
                            "class_name": (
                                CLASS_NAMES[class_id]
                                if 0 <= class_id < len(CLASS_NAMES)
                                else str(class_id)
                            ),
                            "confidence": float(box.conf.item()),
                            "box": [
                                round(float(v), 2)
                                for v in box.xyxy[0].cpu().tolist()
                            ]
                        })

            results.append({
                "model_name": self.model_type,
                "detections_json": json.dumps(detections),
                "detection_count": len(detections)
            })

        return pd.DataFrame(results)


def register_model(model_type, checkpoint, model_name, alias):

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    print(f"\nRegistering {model_type}...")
    print(f"Checkpoint: {checkpoint}")
    print(f"Registry name: {model_name}")

    signature = ModelSignature(
        inputs=Schema([
            ColSpec("string", "image_path")
        ]),
        outputs=Schema([
            ColSpec("string", "model_name"),
            ColSpec("string", "detections_json"),
            ColSpec("long", "detection_count")
        ])
    )

    requirements = [
        "mlflow==3.18.0",
        "pandas",
        "numpy",
        "torch",
    ]

    if model_type == "rfdetr":
        requirements.append("rfdetr==1.12.1")
    else:
        requirements.append("ultralytics==8.4.214")

    with mlflow.start_run(run_name=f"Register_{model_type}"):

        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=TrashCanModel(model_type),
            artifacts={
                "checkpoint": str(checkpoint)
            },
            signature=signature,
            pip_requirements=requirements,
            registered_model_name=model_name,
            await_registration_for=300
        )

    version = str(model_info.registered_model_version)

    client = MlflowClient()

    client.set_registered_model_alias(
        model_name,
        alias,
        version
    )

    print(f"Registered version: {version}")
    print(f"Alias: {alias}")
    print("Registration successful!")

    return version


def main():

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(EXPERIMENT)

    client = MlflowClient()

    print("Databricks Unity Catalog registration")
    print("=" * 50)

    register_model(
        "rfdetr",
        RFDETR_CHECKPOINT,
        RFDETR_NAME,
        "champion"
    )

    register_model(
        "yolo",
        YOLO_CHECKPOINT,
        YOLO_NAME,
        "fallback"
    )

    print("\nRegistered models and aliases:")

    for name in [RFDETR_NAME, YOLO_NAME]:

        model = client.get_registered_model(name)

        print(f"\n{name}")

        for alias, version in model.aliases.items():
            print(f"  {alias} -> version {version}")

    print("\nAll registrations completed.")


if __name__ == "__main__":
    main()
