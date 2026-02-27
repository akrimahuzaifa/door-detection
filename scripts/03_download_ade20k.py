"""
Download ADE20K and extract door annotations as YOLO bounding boxes.
ADE20K is ~3 GB — fits well on your SSD.
"""
import urllib.request
import zipfile
import os
import numpy as np
from PIL import Image
from pathlib import Path
from scipy import ndimage
import shutil
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(r"D:\door-detection")
ADE20K_RAW = PROJECT_ROOT / "datasets" / "ade20k" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "ade20k"

# --- Step 1: Download ---
def download_ade20k():
    url = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
    zip_path = ADE20K_RAW / "ADEChallengeData2016.zip"
    
    ADE20K_RAW.mkdir(parents=True, exist_ok=True)
    
    if zip_path.exists():
        print("ADE20K zip already downloaded.")
    else:
        print(f"Downloading ADE20K (~3 GB)...")
        urllib.request.urlretrieve(url, str(zip_path))
        print("Download complete.")
    
    extract_dir = ADE20K_RAW / "ADEChallengeData2016"
    if not extract_dir.exists():
        print("Extracting...")
        with zipfile.ZipFile(str(zip_path), 'r') as z:
            z.extractall(str(ADE20K_RAW))
        print("Extraction complete.")
    
    return extract_dir

# --- Step 2: Extract door bounding boxes from segmentation masks ---
# In ADE20K, door class index = 133 (verify in objectInfo150.txt)
# Index in annotation PNGs: value 133 corresponds to "door"
DOOR_CLASS_INDEX = 133

def extract_door_bboxes(mask_path, img_w, img_h, min_area_ratio=0.001):
    """Extract door bounding boxes from ADE20K segmentation mask."""
    mask = np.array(Image.open(mask_path))
    door_pixels = (mask == DOOR_CLASS_INDEX).astype(np.uint8)
    
    if door_pixels.sum() == 0:
        return []
    
    labeled, num_features = ndimage.label(door_pixels)
    bboxes = []
    
    for i in range(1, num_features + 1):
        component = (labeled == i)
        rows = np.where(component.any(axis=1))[0]
        cols = np.where(component.any(axis=0))[0]
        
        if len(rows) < 5 or len(cols) < 5:
            continue
        
        y_min, y_max = rows[0], rows[-1]
        x_min, x_max = cols[0], cols[-1]
        
        area = (x_max - x_min) * (y_max - y_min)
        if area / (img_w * img_h) < min_area_ratio:
            continue
        
        cx = ((x_min + x_max) / 2.0) / img_w
        cy = ((y_min + y_max) / 2.0) / img_h
        w = (x_max - x_min) / img_w
        h = (y_max - y_min) / img_h
        
        bboxes.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    
    return bboxes

def process_ade20k(ade20k_dir):
    """Process all ADE20K images and extract door samples."""
    splits = {
        "training": ade20k_dir / "images" / "training",
        "validation": ade20k_dir / "images" / "validation",
    }
    ann_splits = {
        "training": ade20k_dir / "annotations" / "training",
        "validation": ade20k_dir / "annotations" / "validation",
    }
    
    door_images = []
    door_labels = []
    
    for split_name in ["training", "validation"]:
        img_dir = splits[split_name]
        ann_dir = ann_splits[split_name]
        
        if not ann_dir.exists():
            print(f"  Skipping {split_name}: annotations not found")
            continue
        
        for mask_path in sorted(ann_dir.glob("*.png")):
            img_name = mask_path.stem + ".jpg"
            img_path = img_dir / img_name
            
            if not img_path.exists():
                continue
            
            img = Image.open(img_path)
            bboxes = extract_door_bboxes(mask_path, img.width, img.height)
            
            if bboxes:
                door_images.append(img_path)
                door_labels.append(bboxes)
    
    print(f"  Found {len(door_images)} images containing doors")
    return door_images, door_labels

def save_as_yolo(door_images, door_labels):
    """Save extracted data in YOLO format with train/val split."""
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        door_images, door_labels, test_size=0.15, random_state=42
    )
    
    for split, imgs, lbls in [("train", train_imgs, train_lbls), ("val", val_imgs, val_lbls)]:
        img_out = OUTPUT_DIR / "images" / split
        lbl_out = OUTPUT_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        
        for img_path, label_lines in zip(imgs, lbls):
            shutil.copy2(str(img_path), str(img_out / img_path.name))
            with open(lbl_out / (img_path.stem + ".txt"), "w") as f:
                f.write("\n".join(label_lines))
        
        print(f"  {split}: {len(imgs)} images")

    # Dataset YAML
    yaml_content = f"""# ADE20K Door Dataset
path: {OUTPUT_DIR}
train: images/train
val: images/val

names:
  0: door
"""
    with open(OUTPUT_DIR / "dataset.yaml", "w") as f:
        f.write(yaml_content)

if __name__ == "__main__":
    print("=" * 50)
    print("ADE20K Door Dataset Preparation")
    print("=" * 50)
    
    print("\n[1/3] Downloading ADE20K...")
    ade20k_dir = download_ade20k()
    
    print("\n[2/3] Extracting door annotations...")
    door_images, door_labels = process_ade20k(ade20k_dir)
    
    print("\n[3/3] Saving in YOLO format...")
    save_as_yolo(door_images, door_labels)
    
    print("\n✅ ADE20K door dataset ready!")