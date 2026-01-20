#!/usr/bin/env python3
"""Train YOLO model for blueprint symbol detection."""

from ultralytics import YOLO


def train():
    # Load a pretrained YOLOv8 model (nano for faster training)
    model = YOLO("yolov8n.pt")

    # Train the model
    results = model.train(
        data="dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        name="blueprint_symbols",
        patience=20,  # Early stopping
        save=True,
        plots=True,
    )

    print("\nTraining complete!")
    print(f"Best model saved to: {results.save_dir}/weights/best.pt")

    return results


if __name__ == "__main__":
    train()
