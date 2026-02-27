"""
Download Open Images V7 - Door class only.
Expected size: ~2-5 GB for ~5000 images.
Run this from your project root.
"""
import fiftyone as fo
import fiftyone.zoo as foz
import os

# Set where FiftyOne stores downloads (to control disk usage)
os.environ["FIFTYONE_DATASET_ZOO_DIR"] = r"D:\Projects-hp_victus\door-detection\cache"

print("Downloading Open Images V7 - Door class (train split)...")
train_dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=["Door"],
    max_samples=4000,  # Limit to manage disk space
    dataset_name="doors-train",
)
print(f"Train samples downloaded: {len(train_dataset)}")

print("\nDownloading Open Images V7 - Door class (validation split)...")
val_dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="validation",
    label_types=["detections"],
    classes=["Door"],
    max_samples=1000,
    dataset_name="doors-val",
)
print(f"Validation samples downloaded: {len(val_dataset)}")

print("\n✅ Download complete!")
print(f"Total: {len(train_dataset) + len(val_dataset)} images")