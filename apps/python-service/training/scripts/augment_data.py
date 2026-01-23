#!/usr/bin/env python3
"""Generate augmented training data for YOLO symbol detection."""

import cv2
import albumentations as A
import numpy as np
from pathlib import Path
import shutil


def load_yolo_labels(label_path: Path, img_width: int, img_height: int):
    """Load YOLO format labels and convert to albumentations format."""
    bboxes = []
    class_ids = []

    if not label_path.exists() or label_path.stat().st_size == 0:
        return bboxes, class_ids

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:5])
                # Convert YOLO format to albumentations format (x_min, y_min, x_max, y_max normalized)
                x_min = x_center - width / 2
                y_min = y_center - height / 2
                x_max = x_center + width / 2
                y_max = y_center + height / 2
                # Clamp values to [0, 1]
                x_min = max(0, min(1, x_min))
                y_min = max(0, min(1, y_min))
                x_max = max(0, min(1, x_max))
                y_max = max(0, min(1, y_max))
                bboxes.append([x_min, y_min, x_max, y_max])
                class_ids.append(class_id)

    return bboxes, class_ids


def save_yolo_labels(label_path: Path, bboxes: list, class_ids: list):
    """Save bboxes in YOLO format."""
    with open(label_path, 'w') as f:
        for bbox, class_id in zip(bboxes, class_ids):
            x_min, y_min, x_max, y_max = bbox
            # Convert back to YOLO format
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            width = x_max - x_min
            height = y_max - y_min
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def create_augmentation_pipeline():
    """Create augmentation pipeline with various transformations."""
    return A.Compose([
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255), p=0.5),
        A.Affine(
            scale=(0.9, 1.1),
            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            rotate=(-5, 5),
            shear=(-3, 3),
            border_mode=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
            p=0.5
        ),

        # Color/intensity transforms (good for blueprint variations)
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),
            A.CLAHE(clip_limit=2.0, p=1),
            A.RandomGamma(gamma_limit=(80, 120), p=1),
        ], p=0.7),

        # Noise and blur (simulate scan quality variations)
        A.OneOf([
            A.GaussNoise(std_range=(0.02, 0.08), p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=1),
            A.MotionBlur(blur_limit=(3, 5), p=1),
        ], p=0.3),

        # Simulate paper/scan artifacts
        A.OneOf([
            A.ImageCompression(quality_range=(70, 95), p=1),
            A.Posterize(num_bits=(6, 7), p=1),
        ], p=0.2),

    ], bbox_params=A.BboxParams(
        format='albumentations',
        min_visibility=0.3,
        min_area=100,
    ))


def augment_dataset(
    source_images: str = "labeled_data/images",
    source_labels: str = "labeled_data/labels",
    output_dir: str = "augmented_data",
    augmentations_per_image: int = 10
):
    """Generate augmented dataset."""
    source_img_path = Path(source_images)
    source_lbl_path = Path(source_labels)
    output_path = Path(output_dir)

    # Create output directories
    (output_path / "images").mkdir(parents=True, exist_ok=True)
    (output_path / "labels").mkdir(parents=True, exist_ok=True)

    transform = create_augmentation_pipeline()

    images = list(source_img_path.glob("*.png"))
    total_generated = 0

    print(f"Augmenting {len(images)} images with {augmentations_per_image} variations each...")

    for img_path in images:
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  Warning: Could not load {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Load labels
        label_path = source_lbl_path / f"{img_path.stem}.txt"
        bboxes, class_ids = load_yolo_labels(label_path, w, h)

        # Copy original
        shutil.copy(img_path, output_path / "images" / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, output_path / "labels" / label_path.name)
        total_generated += 1

        # Skip augmentation if no labels
        if not bboxes:
            continue

        # Generate augmented versions
        for i in range(augmentations_per_image):
            try:
                transformed = transform(image=img, bboxes=bboxes, class_labels=class_ids)

                aug_img = transformed['image']
                aug_bboxes = transformed['bboxes']
                aug_class_ids = transformed['class_labels']

                # Only save if we still have bboxes after augmentation
                if aug_bboxes:
                    aug_name = f"{img_path.stem}_aug{i:02d}"

                    # Save augmented image
                    aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(output_path / "images" / f"{aug_name}.png"), aug_img_bgr)

                    # Save augmented labels
                    save_yolo_labels(
                        output_path / "labels" / f"{aug_name}.txt",
                        aug_bboxes,
                        aug_class_ids
                    )
                    total_generated += 1

            except Exception as e:
                print(f"  Warning: Augmentation failed for {img_path.name} #{i}: {e}")

    print(f"\nGenerated {total_generated} images in {output_dir}/")
    return total_generated


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Augment training data")
    parser.add_argument("--images", "-i", default="images", help="Source images directory")
    parser.add_argument("--labels", "-l", default="labels", help="Source labels directory")
    parser.add_argument("--output", "-o", default="augmented", help="Output directory")
    parser.add_argument("--augmentations", "-n", type=int, default=10, help="Augmentations per image")

    args = parser.parse_args()

    augment_dataset(
        source_images=args.images,
        source_labels=args.labels,
        output_dir=args.output,
        augmentations_per_image=args.augmentations,
    )


if __name__ == "__main__":
    main()
