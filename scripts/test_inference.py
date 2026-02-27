#!/usr/bin/env python3
"""
Run inference with the trained YOLOv8 model on a folder of images and save annotated outputs.
Usage:
  conda activate door-detection
  python scripts/test_inference.py --model "models/base/yolov8n_doors/weights/best.pt" --source "datasets/open_images/images/val" --out "output/annotated"

  python scripts/test_inference.py --model "D:/Projects-hp_victus/door-detection/models/base/yolov8n_doors/weights/best.pt" --source "D:/Projects-hp_victus/door-detection/datasets/open_images/images/val" --out "D:/Projects-hp_victus/door-detection/output/annotated"
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

def run(model_path, source_dir, out_dir, conf=0.25, imgsz=640):
    model = YOLO(model_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(Path(source_dir).glob("*.*"))
    print(f"Found {len(imgs)} files in {source_dir}")

    for img in imgs:
        results = model(img.as_posix(), conf=conf, imgsz=imgsz, verbose=False)
        # results[0].plot() returns PIL or numpy image depending on version
        annotated = results[0].plot()
        out_path = out_dir / img.name
        # Ultralyics returns numpy array -> use cv2 if needed, but save via PIL if available
        try:
            from PIL import Image
            if hasattr(annotated, "shape"):
                import cv2
                cv2.imwrite(out_path.as_posix(), annotated[:, :, ::-1])
            else:
                annotated.save(out_path)
        except Exception:
            # fallback: ultralytics can save automatically via results.save()
            results.save(out_dir.as_posix())
    print(f"Saved annotated images to: {out_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--out", default="output/annotated")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    run(args.model, args.source, args.out, args.conf, args.imgsz)