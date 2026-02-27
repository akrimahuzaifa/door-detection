"""
Base training of YOLOv8n on combined door datasets.
Optimized for: RTX 4060 8GB VRAM, 16GB RAM, Windows.
"""
import os
import multiprocessing
import torch
from ultralytics import YOLO
from pathlib import Path

# --- Pre-flight checks ---
print("=" * 60)
print("PRE-TRAINING SYSTEM CHECK")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:             {torch.cuda.get_device_name(0)}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM:            {vram_gb:.1f} GB")
print(f"CPU cores:       {os.cpu_count()}")
print()

# Safety check
if not torch.cuda.is_available():
    print("❌ CUDA not available! Training will be VERY slow on CPU.")
    print("   Check your NVIDIA driver and PyTorch CUDA installation.")
    input("Press Enter to continue anyway, or Ctrl+C to abort...")

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "datasets" / "combined" / "dataset.yaml"

# Verify dataset exists
if not DATASET_YAML.exists():
    print(f"❌ Dataset YAML not found: {DATASET_YAML}")
    print("   Run scripts 01-04 first!")
    exit(1)

# --- Training ---
def main():
    print("\n" + "=" * 60)
    print("STARTING BASE TRAINING")
    print("=" * 60)

    # Load YOLOv8-nano pretrained on COCO (transfer learning)
    model = YOLO("yolov8n.pt")  # Downloads automatically if not present

    results = model.train(
        data=str(DATASET_YAML),

        # --- Hardware-optimized settings ---
        epochs=100,
        batch=8,                  # ⚠️ 8 for 8GB VRAM; try 16 if no OOM
        imgsz=640,
        device=0,                 # GPU 0 (your RTX 4060)
        workers=8,                # Data loader threads
        cache="disk",           # Cache images to SSD (saves RAM!)

        # --- Training hyperparameters ---
        patience=20,              # Early stopping
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,

        # --- Augmentations ---
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.1,
        perspective=0.0005,

        # --- Output ---
        project=str(PROJECT_ROOT / "models" / "base"),
        name="yolov8n_doors",
        exist_ok=True,
        verbose=True,
        plots=True,
        save=True,
        save_period=10,           # Save checkpoint every 10 epochs
    )

    # --- Results ---
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    metrics = model.val()
    print(f"  mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"  Precision:     {metrics.box.mp:.4f}")
    print(f"  Recall:        {metrics.box.mr:.4f}")

    best_model = PROJECT_ROOT / "models" / "base" / "yolov8n_doors" / "weights" / "best.pt"
    print(f"\n  Best model saved to: {best_model}")
    try:
        print(f"  Model size: {best_model.stat().st_size / 1024**2:.1f} MB")
    except Exception:
        pass


if __name__ == '__main__':
    # Required on Windows to safely start multiprocessing workers
    try:
        multiprocessing.freeze_support()
    except Exception:
        pass
    main()