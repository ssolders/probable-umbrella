#!/usr/bin/env python3
"""
Create Label Studio import to verify augmented images and their labels.

Usage:
    python verify_augmentation.py --sample 20
"""

import argparse
import json
import random
from pathlib import Path

# Classes matching the cleaned export
CLASSES = [
    "outlet",
    "appliance_connection",
    "switch",
    "light",
    "junction_box",
    "distribution_board",
    "communication",
    "safety",
    "other",
]

TRAINING_DIR = Path(__file__).parent.parent
AUGMENTED_IMAGES = TRAINING_DIR / "augmented" / "images"
AUGMENTED_LABELS = TRAINING_DIR / "augmented" / "labels"
LOCAL_STORAGE_PATH = "/label-studio/data/augmented/images"


def create_verification_import(sample_size: int = 20, output_file: str = "verify_augmentation.json"):
    """Create Label Studio import for verifying augmented data."""

    # Get augmented images (those with _aug in the name)
    aug_images = sorted([f for f in AUGMENTED_IMAGES.glob("*_aug*.png")])

    if not aug_images:
        print("No augmented images found!")
        return

    # Sample random images
    if sample_size < len(aug_images):
        sampled = random.sample(aug_images, sample_size)
    else:
        sampled = aug_images

    print(f"Creating verification import for {len(sampled)} augmented images...")

    tasks = []
    for img_path in sorted(sampled):
        label_path = AUGMENTED_LABELS / f"{img_path.stem}.txt"

        task = {
            "image": f"/data/local-files/?d=augmented/images/{img_path.name}"
        }

        # Add labels as predictions
        if label_path.exists():
            annotations = []
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # Convert YOLO to Label Studio format
                        x = (x_center - width / 2) * 100
                        y = (y_center - height / 2) * 100
                        w = width * 100
                        h = height * 100

                        # Clamp values
                        x = max(0, min(100 - w, x))
                        y = max(0, min(100 - h, y))

                        class_name = CLASSES[class_id] if class_id < len(CLASSES) else f"class_{class_id}"

                        annotations.append({
                            "id": f"result_{len(annotations)}",
                            "type": "rectanglelabels",
                            "from_name": "obj",
                            "to_name": "image",
                            "value": {
                                "x": x,
                                "y": y,
                                "width": w,
                                "height": h,
                                "rotation": 0,
                                "rectanglelabels": [class_name]
                            }
                        })

            if annotations:
                task["predictions"] = [{
                    "model_version": "augmented_verification",
                    "result": annotations
                }]

        tasks.append(task)

    output_path = TRAINING_DIR / output_file
    with open(output_path, 'w') as f:
        json.dump(tasks, f, indent=2)

    print(f"Created {output_path} with {len(tasks)} tasks")
    print(f"\nTo verify in Label Studio:")
    print(f"1. Add local storage pointing to: /label-studio/data/augmented/images")
    print(f"2. Import: {output_file}")
    print(f"3. Check that bounding boxes align with symbols")


def main():
    parser = argparse.ArgumentParser(description="Create verification import for augmented data")
    parser.add_argument("--sample", "-n", type=int, default=20, help="Number of images to sample")
    parser.add_argument("--output", "-o", default="verify_augmentation.json", help="Output JSON file")

    args = parser.parse_args()

    create_verification_import(args.sample, args.output)


if __name__ == "__main__":
    main()
