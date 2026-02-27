#!/usr/bin/env python3
"""
Visualize detections (boxes + masks) for a single image and save or display result.

Usage examples:
  conda activate door-detection
  python scripts/visualize_inference.py --model "models/base/yolov8n_doors/weights/best.pt" --image "test-images/door.webp" --out output/vis --show

This will save output/vis/door.webp (annotated) and open a window if --show is provided.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# Color palette for boxes
PALETTE = [
    (56, 196, 0), (0, 150, 255), (255, 120, 0), (255, 0, 110),
    (0, 200, 200), (170, 0, 255), (0, 90, 255)
]

def draw_mask_on_image(img, mask, color=(0,255,0), alpha=0.4):
    """Overlay a boolean mask on img with given color and alpha. mask: HxW boolean or 0/1."""
    if mask.dtype != np.uint8:
        mask = (mask > 0.5).astype(np.uint8)
    colored = np.zeros_like(img, dtype=np.uint8)
    colored[:] = color
    # Make 3-channel mask
    m3 = np.stack([mask]*3, axis=-1).astype(bool)
    # Blend
    img[m3] = cv2.addWeighted(img, 1.0 - alpha, colored, alpha, 0)[m3]
    return img

def manual_draw(results, orig_img):
    """
    Draw boxes, labels and masks manually (fallback).
    results: ultralytics Results object (single image results[0])
    orig_img: BGR numpy array (cv2)
    """
    r = results[0]
    img = orig_img.copy()
    h, w = img.shape[:2]

    # Boxes
    if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
        for i, box in enumerate(r.boxes):
            # xyxy in box.xyxy: Tensor-like -> convert to list
            xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy, "shape") else box.xyxy.tolist()
            x1, y1, x2, y2 = map(int, xyxy[:4])
            conf = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
            cls = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
            color = PALETTE[cls % len(PALETTE)]
            # Rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=2)
            # Label text
            label = f"door {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)

    # Masks (if available)
    if hasattr(r, "masks") and r.masks is not None:
        try:
            # r.masks.data is a torch tensor or numpy array in some versions
            masks = r.masks.data
            # Convert masks to numpy if needed
            if not isinstance(masks, np.ndarray):
                masks = masks.cpu().numpy()
            # masks shape usually (N,H,W) or (N,1,H,W)
            if masks.ndim == 4:
                masks = masks[:,0]
            for i in range(masks.shape[0]):
                mask = masks[i]
                color = PALETTE[i % len(PALETTE)]
                img = draw_mask_on_image(img, (mask > 0.5).astype(np.uint8), color=color, alpha=0.35)
        except Exception:
            # Some ultralytics versions expose masks differently: r.masks.masks
            try:
                masks = r.masks.masks
                if not isinstance(masks, np.ndarray):
                    masks = masks.cpu().numpy()
                for i in range(masks.shape[0]):
                    mask = masks[i]
                    color = PALETTE[i % len(PALETTE)]
                    img = draw_mask_on_image(img, (mask > 0.5).astype(np.uint8), color=color, alpha=0.35)
            except Exception:
                pass

    return img

def visualize(model_path, image_path, out_dir, show=False, conf=0.25, imgsz=640):
    model = YOLO(model_path)
    img_path = Path(image_path)
    assert img_path.exists(), f"Image not found: {img_path}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run inference
    results = model(img_path.as_posix(), conf=conf, imgsz=imgsz, verbose=False)
    # Try ultralytics' plot (best and simplest)
    try:
        annotated = results[0].plot()  # may return numpy array (BGR) or PIL
        # If PIL, convert to numpy BGR
        if not isinstance(annotated, np.ndarray):
            from PIL import Image
            annotated = np.array(annotated)
            # If RGB convert to BGR for OpenCV saving
            if annotated.shape[2] == 3:
                annotated = annotated[:, :, ::-1]
        out_path = out_dir / img_path.name
        cv2.imwrite(out_path.as_posix(), annotated)
        print(f"Saved annotated image to: {out_path}")
        if show:
            cv2.imshow("Annotated", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    except Exception as e:
        print("Built-in plot() failed or not available, falling back to manual draw:", e)

    # Fallback manual drawing
    orig = cv2.imread(img_path.as_posix())
    vis = manual_draw(results, orig)
    out_path = out_dir / img_path.name
    cv2.imwrite(out_path.as_posix(), vis)
    print(f"Saved annotated image to: {out_path}")
    if show:
        cv2.imshow("Annotated", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to .pt or exported model")
    p.add_argument("--image", required=True, help="Path to input image")
    p.add_argument("--out", default="output/vis", help="Directory to save annotated image(s)")
    p.add_argument("--show", action="store_true", help="Display the annotated image in a window")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    visualize(args.model, args.image, args.out, args.show, args.conf, args.imgsz)