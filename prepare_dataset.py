#!/usr/bin/env python3
"""Prepare dataset for YOLO training by splitting into train/val sets."""

import shutil
import random
from pathlib import Path

def prepare_dataset(
    source_images: str = "labeled_data/images",
    source_labels: str = "labeled_data/labels",
    output_dir: str = "dataset",
    val_split: float = 0.2,
    seed: int = 42
):
    """Split dataset into train and validation sets."""
    random.seed(seed)

    source_img_path = Path(source_images)
    source_lbl_path = Path(source_labels)
    output_path = Path(output_dir)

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
        shutil.copy(img_path, output_path / "train/images" / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, output_path / "train/labels" / label_path.name)

    for img_path in val_images:
        label_path = source_lbl_path / f"{img_path.stem}.txt"
        shutil.copy(img_path, output_path / "val/images" / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, output_path / "val/labels" / label_path.name)

    print(f"\nDataset prepared in {output_dir}/")

if __name__ == "__main__":
    prepare_dataset()
