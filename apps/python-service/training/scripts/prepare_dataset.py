#!/usr/bin/env python3
"""Prepare dataset for YOLO training by splitting into train/val sets."""

import argparse
import shutil
import random
from pathlib import Path

# Class names matching the cleaned export
CLASS_NAMES = [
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


def prepare_dataset(
    source_images: str,
    source_labels: str,
    output_dir: str = "dataset",
    val_split: float = 0.2,
    seed: int = 42
):
    """Split dataset into train and validation sets."""
    random.seed(seed)

    source_img_path = Path(source_images)
    source_lbl_path = Path(source_labels)
    output_path = Path(output_dir)

    # Create output directories
    for split in ["train", "val"]:
        (output_path / split / "images").mkdir(parents=True, exist_ok=True)
        (output_path / split / "labels").mkdir(parents=True, exist_ok=True)

    # Get all image files
    images = list(source_img_path.glob("*.png"))
    random.shuffle(images)

    # Calculate split
    val_count = int(len(images) * val_split)
    val_images = images[:val_count]
    train_images = images[val_count:]

    print(f"Total images: {len(images)}")
    print(f"Training: {len(train_images)}")
    print(f"Validation: {len(val_images)}")

    # Copy files
    for img_path in train_images:
        label_path = source_lbl_path / f"{img_path.stem}.txt"
        shutil.copy(img_path, output_path / "train" / "images" / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, output_path / "train" / "labels" / label_path.name)

    for img_path in val_images:
        label_path = source_lbl_path / f"{img_path.stem}.txt"
        shutil.copy(img_path, output_path / "val" / "images" / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, output_path / "val" / "labels" / label_path.name)

    # Create data.yaml for YOLO
    data_yaml_path = output_path / "data.yaml"
    with open(data_yaml_path, 'w') as f:
        f.write(f"path: {output_path.absolute()}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n")
        f.write(f"\nnc: {len(CLASS_NAMES)}\n")
        f.write(f"names: {CLASS_NAMES}\n")

    print(f"\nDataset prepared in {output_dir}/")
    print(f"Data config: {data_yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for YOLO training")
    parser.add_argument("--images", "-i", default="augmented/images", help="Source images directory")
    parser.add_argument("--labels", "-l", default="augmented/labels", help="Source labels directory")
    parser.add_argument("--output", "-o", default="dataset", help="Output directory")
    parser.add_argument("--val-split", "-v", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    prepare_dataset(
        source_images=args.images,
        source_labels=args.labels,
        output_dir=args.output,
        val_split=args.val_split,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
