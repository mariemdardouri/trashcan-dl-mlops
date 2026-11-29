
from pathlib import Path
import torch
from rfdetr import RFDETRSmall


def main():

    PROJECT_DIR = Path(__file__).resolve().parents[1]

    DATASET_DIR = (
        PROJECT_DIR / "data" / "processed" / "trashcan_yolo_corrected"
    )

    # Separate folder to preserve previous experiment logs
    OUTPUT_DIR = (
        PROJECT_DIR / "runs" / "rfdetr" / "exp9_rfdetr_small_workers2"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available!")

    print("=" * 60)
    print("TRASHCAN - EXPERIMENT 9: RF-DETR SMALL")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", DATASET_DIR)
    print("Output:", OUTPUT_DIR)

    if not (DATASET_DIR / "data.yaml").exists():
        raise FileNotFoundError("data.yaml not found!")

    model = RFDETRSmall()

    print("\nStarting RF-DETR Small training...", flush=True)

    model.train(
        dataset_dir=str(DATASET_DIR),
        epochs=12,
        batch_size=1,
        grad_accum_steps=4,
        lr=0.0001,
        num_workers=2,
        output_dir=str(OUTPUT_DIR),
        progress_bar="rich",
    )

    print("\nTraining finished!")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
