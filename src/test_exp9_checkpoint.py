
from pathlib import Path
import torch
from rfdetr import RFDETRSmall

PROJECT_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    PROJECT_DIR
    / "runs"
    / "rfdetr"
    / "exp9_rfdetr_small_workers2"
    / "checkpoint_best_ema.pth"
)

print("=" * 60)
print("RF-DETR EXPERIMENT 9 - CHECKPOINT VERIFICATION")
print("=" * 60)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available!")

print("GPU:", torch.cuda.get_device_name(0))
print("Checkpoint:", CHECKPOINT)

if not CHECKPOINT.exists():
    raise FileNotFoundError(CHECKPOINT)

print("\nLoading trained checkpoint...", flush=True)

model = RFDETRSmall.from_checkpoint(str(CHECKPOINT))

print("\nCheckpoint loaded successfully!")
print("Model:", type(model).__name__)
print("Number of classes:", model.model_config.num_classes)
print("Resolution:", model.model_config.resolution)
print("Device:", model.model_config.device)
