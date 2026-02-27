#!/usr/bin/env python3
"""
Benchmark inference speed for the YOLO model (average, median, FPS).
Usage:
  python scripts/benchmark_inference.py --model <model.pt_or_onnx> --image <path_to_image> --runs 200

  python scripts/benchmark_inference.py --model "models/base/yolov8n_doors/weights/best.pt" --image "datasets/open_images/images/val/00005bf623ff1ac2.jpg" --runs 200
"""
import time
import argparse
import numpy as np
from ultralytics import YOLO
from PIL import Image
import cv2

def benchmark(model_path, image_path, runs=100, imgsz=640):
    model = YOLO(model_path)
    img = cv2.imread(image_path)
    assert img is not None, "Cannot read image"

    # Warmup
    for _ in range(5):
        model(img, imgsz=imgsz, conf=0.25)

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        model(img, imgsz=imgsz, conf=0.25)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    arr = np.array(times)
    print(f"Runs: {runs}")
    print(f"Mean: {arr.mean():.1f} ms ({1000.0/arr.mean():.1f} FPS)")
    print(f"Median: {np.median(arr):.1f} ms")
    print(f"P95: {np.percentile(arr,95):.1f} ms")
    print(f"P99: {np.percentile(arr,99):.1f} ms")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    benchmark(args.model, args.image, args.runs, args.imgsz)