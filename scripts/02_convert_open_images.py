"""
Convert downloaded Open Images data to YOLO format.
Reads directly from FiftyOne's download directory — no database needed.
"""
import csv
import shutil
from pathlib import Path
from collections import defaultdict

# ============================================================
# PATHS (exact for your system)
# ============================================================
PROJECT_ROOT = Path(r"D:\Projects-hp_victus\door-detection")
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "open_images"
FIFTYONE_DIR = Path(r"C:\Users\Akrima-HPVictus\fiftyone\open-images-v7")

SPLITS = {
    "train": {
        "images": FIFTYONE_DIR / "train" / "data",
        "annotations": FIFTYONE_DIR / "train" / "labels" / "detections.csv",
        "classes": FIFTYONE_DIR / "train" / "metadata" / "classes.csv",
        "output_name": "train",
    },
    "validation": {
        "images": FIFTYONE_DIR / "validation" / "data",
        "annotations": FIFTYONE_DIR / "validation" / "labels" / "detections.csv",
        "classes": FIFTYONE_DIR / "validation" / "metadata" / "classes.csv",
        "output_name": "val",
    },
}

# ============================================================
# Step 1: Find the Door class MID
# ============================================================
def find_door_mid(classes_csv):
    """Find the Machine ID (MID) for 'Door' in Open Images."""
    print(f"  Reading classes from: {classes_csv}")
    with open(classes_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[1].strip().lower() == "door":
                mid = row[0].strip()
                print(f"  ✅ Door class MID: {mid}")
                return mid
    # Fallback: known Door MID in Open Images
    print("  ⚠️ Door not found in CSV, using known MID: /m/02dgv")
    return "/m/02dgv"

# ============================================================
# Step 2: Parse annotation CSV for Door bounding boxes
# ============================================================
def load_door_annotations(annotations_csv, door_mid):
    """
    Parse Open Images detection CSV and extract Door bounding boxes.
    
    Open Images CSV columns:
    ImageID, Source, LabelName, Confidence, XMin, XMax, YMin, YMax,
    IsOccluded, IsTruncated, IsGroupOf, IsDepiction, IsInside
    """
    print(f"  Reading annotations from: {annotations_csv}")
    annotations = defaultdict(list)  # image_id -> list of (xmin, xmax, ymin, ymax)
    
    total_rows = 0
    door_rows = 0
    
    with open(annotations_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            if row["LabelName"].strip() == door_mid:
                image_id = row["ImageID"].strip()
                xmin = float(row["XMin"])
                xmax = float(row["XMax"])
                ymin = float(row["YMin"])
                ymax = float(row["YMax"])
                annotations[image_id].append((xmin, xmax, ymin, ymax))
                door_rows += 1
    
    print(f"  Total annotation rows: {total_rows:,}")
    print(f"  Door annotations: {door_rows:,} across {len(annotations):,} images")
    return annotations

# ============================================================
# Step 3: Convert to YOLO format
# ============================================================
def convert_split(split_config, door_mid):
    """Convert one split (train or val) to YOLO format."""
    images_dir = split_config["images"]
    annotations_csv = split_config["annotations"]
    output_name = split_config["output_name"]
    
    img_out = OUTPUT_DIR / "images" / output_name
    lbl_out = OUTPUT_DIR / "labels" / output_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    
    # Verify paths exist
    if not images_dir.exists():
        print(f"  ❌ Image directory not found: {images_dir}")
        return 0
    if not annotations_csv.exists():
        print(f"  ❌ Annotations file not found: {annotations_csv}")
        return 0
    
    # Count available images
    all_images = {f.stem: f for f in images_dir.glob("*.jpg")}
    print(f"  Available images: {len(all_images):,}")
    
    # Load annotations
    annotations = load_door_annotations(annotations_csv, door_mid)
    
    # Match images with door annotations
    converted = 0
    skipped_no_annotation = 0
    skipped_tiny = 0
    
    for image_id, img_path in all_images.items():
        if image_id not in annotations:
            skipped_no_annotation += 1
            continue
        
        # Convert bounding boxes to YOLO format
        yolo_lines = []
        for (xmin, xmax, ymin, ymax) in annotations[image_id]:
            # Open Images: xmin, xmax, ymin, ymax (normalized 0-1)
            # YOLO: class_id x_center y_center width height (normalized 0-1)
            w = xmax - xmin
            h = ymax - ymin
            cx = xmin + w / 2.0
            cy = ymin + h / 2.0
            
            # Filter out very small boxes (noise)
            if w > 0.01 and h > 0.02:
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            else:
                skipped_tiny += 1
        
        if yolo_lines:
            # Copy image
            shutil.copy2(str(img_path), str(img_out / img_path.name))
            # Write YOLO label file
            label_file = lbl_out / (image_id + ".txt")
            with open(label_file, "w") as f:
                f.write("\n".join(yolo_lines))
            converted += 1
    
    print(f"  ✅ Converted: {converted} images with door annotations")
    print(f"     Skipped (no door annotation): {skipped_no_annotation}")
    print(f"     Skipped (tiny boxes): {skipped_tiny}")
    return converted

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("OPEN IMAGES → YOLO FORMAT CONVERSION")
    print("=" * 60)
    
    # Find Door class MID
    print("\n[1/3] Finding Door class ID...")
    classes_csv = SPLITS["train"]["classes"]
    if not classes_csv.exists():
        classes_csv = SPLITS["validation"]["classes"]
    door_mid = find_door_mid(classes_csv)
    
    # Convert each split
    total_train = 0
    total_val = 0
    
    for split_name, split_config in SPLITS.items():
        print(f"\n[2/3] Converting {split_name} split...")
        count = convert_split(split_config, door_mid)
        if split_config["output_name"] == "train":
            total_train = count
        else:
            total_val = count
    
    # Create dataset YAML
    print(f"\n[3/3] Creating dataset YAML...")
    yaml_content = f"""# Open Images Door Dataset (converted to YOLO format)
path: {OUTPUT_DIR}
train: images/train
val: images/val

names:
  0: door

# Stats: {total_train} train, {total_val} val images
# Source: Open Images V7, Door class (MID: {door_mid})
"""
    
    yaml_path = OUTPUT_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"✅ CONVERSION COMPLETE!")
    print(f"{'='*60}")
    print(f"   Train images: {total_train}")
    print(f"   Val images:   {total_val}")
    print(f"   Dataset YAML: {yaml_path}")
    print(f"   Images dir:   {OUTPUT_DIR / 'images'}")
    print(f"   Labels dir:   {OUTPUT_DIR / 'labels'}")
    
    # Verify a sample
    print(f"\n--- Sample verification ---")
    sample_labels = list((OUTPUT_DIR / "labels" / "train").glob("*.txt"))
    if sample_labels:
        sample = sample_labels[0]
        print(f"   Label file: {sample.name}")
        with open(sample) as f:
            content = f.read()
        print(f"   Content: {content.strip()}")
        # Check matching image exists
        img_name = sample.stem + ".jpg"
        img_path = OUTPUT_DIR / "images" / "train" / img_name
        print(f"   Image exists: {img_path.exists()}")

# """ V1
# Convert downloaded Open Images data to YOLO format.
# """
# import fiftyone as fo
# import shutil
# import os
# from pathlib import Path

# PROJECT_ROOT = Path(r"D:\door-detection")  # Adjust to your project path
# OUTPUT_DIR = PROJECT_ROOT / "datasets" / "open_images"

# def convert_split(dataset_name, split_name):
#     """Convert a FiftyOne dataset split to YOLO format."""
#     dataset = fo.load_dataset(dataset_name)
#     img_dir = OUTPUT_DIR / "images" / split_name
#     lbl_dir = OUTPUT_DIR / "labels" / split_name

#     img_dir.mkdir(parents=True, exist_ok=True)
#     lbl_dir.mkdir(parents=True, exist_ok=True)

#     converted = 0
#     skipped = 0

#     for sample in dataset:
#         img_path = Path(sample.filepath)
#         if not img_path.exists():
#             skipped += 1
#             continue

#         img_name = img_path.name
#         label_name = img_path.stem + ".txt"

#         # Copy image
#         shutil.copy2(str(img_path), str(img_dir / img_name))

#         # Extract door bounding boxes
#         lines = []
#         if sample.ground_truth and sample.ground_truth.detections:
#             for det in sample.ground_truth.detections:
#                 label = det.label.lower()
#                 if "door" in label:
#                     # FiftyOne format: [x_top_left, y_top_left, width, height] (normalized)
#                     x, y, w, h = det.bounding_box
#                     # YOLO format: [class_id, x_center, y_center, width, height] (normalized)
#                     cx = x + w / 2.0
#                     cy = y + h / 2.0
#                     lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

#         if lines:
#             with open(lbl_dir / label_name, "w") as f:
#                 f.write("\n".join(lines))
#             converted += 1
#         else:
#             # Remove image if no door annotations
#             (img_dir / img_name).unlink(missing_ok=True)
#             skipped += 1

#     print(f"  {split_name}: {converted} images with doors, {skipped} skipped")
#     return converted

# print("Converting Open Images to YOLO format...")
# train_count = convert_split("doors-train", "train")
# val_count = convert_split("doors-val", "val")

# # Create dataset YAML
# yaml_content = f"""# Open Images Door Dataset
# path: {OUTPUT_DIR}
# train: images/train
# val: images/val

# names:
#   0: door

# # Stats: {train_count} train, {val_count} val images
# """

# yaml_path = OUTPUT_DIR / "dataset.yaml"
# with open(yaml_path, "w") as f:
#     f.write(yaml_content)

# print(f"\n✅ Conversion complete!")
# print(f"Dataset YAML: {yaml_path}")
# print(f"Train images: {train_count}")
# print(f"Val images:   {val_count}")