#!/usr/bin/env python3
"""
Train YOLOv8 on Swedish electrical blueprint symbols.

Usage:
    python train.py --data ../dataset/data.yaml --epochs 100
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def train(
    data_yaml: str,
    epochs: int = 100,
    model_size: str = "n",
    imgsz: int = 640,
    batch: int = 16,
    name: str = "blueprint-symbols",
    resume: bool = False,
    device: str = "mps",
):
    """
    Train YOLOv8 model on blueprint symbol dataset.

    Args:
        data_yaml: Path to data.yaml configuration
        epochs: Number of training epochs
        model_size: YOLO model size (n, s, m, l, x)
        imgsz: Image size for training
        batch: Batch size
        name: Name for this training run
        resume: Resume from last checkpoint
        device: Device to train on (mps for Apple Silicon, cuda, cpu)
    """
    # Load pretrained model
    model_name = f"yolov8{model_size}.pt"
    model = YOLO(model_name)

    print(f"Starting training with {model_name}")
    print(f"Data config: {data_yaml}")
    print(f"Epochs: {epochs}, Image size: {imgsz}, Batch: {batch}, Device: {device}")

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        device=device,
        patience=20,  # Early stopping patience
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        plots=True,
        resume=resume,

        # Augmentation settings tuned for technical drawings
        hsv_h=0.0,      # No hue shift (symbols are typically black/white)
        hsv_s=0.0,      # No saturation shift
        hsv_v=0.2,      # Small brightness variation
        degrees=0,      # No rotation (blueprints are axis-aligned)
        translate=0.1,  # Small translation
        scale=0.2,      # Some scale variation
        fliplr=0.0,     # No horizontal flip (text would be mirrored)
        flipud=0.0,     # No vertical flip
        mosaic=0.5,     # Reduced mosaic augmentation
    )

    print(f"\nTraining complete!")
    print(f"Best model saved to: runs/detect/{name}/weights/best.pt")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on blueprint symbols")
    parser.add_argument("--data", "-d", required=True, help="Path to data.yaml")
    parser.add_argument("--epochs", "-e", type=int, default=100, help="Training epochs")
    parser.add_argument("--model", "-m", default="n", choices=["n", "s", "m", "l", "x"],
                        help="Model size (n=nano, s=small, m=medium, l=large, x=xlarge)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", "-b", type=int, default=16, help="Batch size")
    parser.add_argument("--name", "-n", default="blueprint-symbols", help="Run name")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--device", default="mps", help="Device: mps (Apple Silicon), cuda, cpu")

    args = parser.parse_args()

    train(
        data_yaml=args.data,
        epochs=args.epochs,
        model_size=args.model,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        resume=args.resume,
        device=args.device,
    )


if __name__ == "__main__":
    main()
