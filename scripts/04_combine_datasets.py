"""
Combine Open Images and ADE20K door datasets into one unified dataset.
This merged dataset will be used for base training.
"""
import shutil
from pathlib import Path

# Auto-detect project root (parent of this scripts/ folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_DATASETS = [
    PROJECT_ROOT / "datasets" / "open_images",
    PROJECT_ROOT / "datasets" / "ade20k",
    # Add more datasets here as you download them
]

COMBINED_DIR = PROJECT_ROOT / "datasets" / "combined"

def combine_datasets():
    total_train = 0
    total_val = 0
    
    for split in ["train", "val"]:
        img_out = COMBINED_DIR / "images" / split
        lbl_out = COMBINED_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
    
    for ds_dir in SOURCE_DATASETS:
        ds_name = ds_dir.name
        print(f"\nMerging: {ds_name}")
        
        for split in ["train", "val"]:
            img_src = ds_dir / "images" / split
            lbl_src = ds_dir / "labels" / split
            
            if not img_src.exists():
                print(f"  ⚠️ {split} images not found, skipping")
                continue
            
            count = 0
            for img_file in img_src.glob("*.*"):
                if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                    continue
                
                # Prefix with dataset name to avoid filename collisions
                new_name = f"{ds_name}_{img_file.name}"
                label_file = lbl_src / (img_file.stem + ".txt")
                
                if not label_file.exists():
                    continue
                
                # Copy image and label
                shutil.copy2(
                    str(img_file),
                    str(COMBINED_DIR / "images" / split / new_name)
                )
                shutil.copy2(
                    str(label_file),
                    str(COMBINED_DIR / "labels" / split / (f"{ds_name}_{img_file.stem}.txt"))
                )
                count += 1
            
            if split == "train":
                total_train += count
            else:
                total_val += count
            print(f"  {split}: {count} images")
    
    # Create combined dataset YAML
    yaml_content = f"""# Combined Door Detection Dataset
path: {COMBINED_DIR}
train: images/train
val: images/val

names:
  0: door

# Stats: {total_train} train, {total_val} val images
# Sources: {', '.join(d.name for d in SOURCE_DATASETS)}
"""
    yaml_path = COMBINED_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    print(f"\n{'='*50}")
    print(f"✅ Combined dataset ready!")
    print(f"   Train: {total_train} images")
    print(f"   Val:   {total_val} images")
    print(f"   YAML:  {yaml_path}")

if __name__ == "__main__":
    combine_datasets()