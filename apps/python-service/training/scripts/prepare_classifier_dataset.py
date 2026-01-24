#!/usr/bin/env python3
"""
Prepare a dataset for training an attribute classifier from Label Studio exports.

This script:
1. Reads Label Studio JSON export
2. Extracts crops for each bounding box
3. Associates attributes with each crop
4. Saves crops and labels for classifier training

Usage:
    python prepare_classifier_dataset.py \
        --export path/to/labelstudio_export.json \
        --images-dir path/to/images \
        --output-dir path/to/classifier_dataset
"""

import argparse
import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_label_studio_export(export_path: Path) -> list[dict]:
    """Parse Label Studio JSON export and extract annotations with attributes."""
    with open(export_path) as f:
        data = json.load(f)

    annotations = []

    for task in data:
        if not task.get("annotations"):
            continue

        # Get image path from task data
        image_path = task.get("data", {}).get("image", "")
        if not image_path:
            continue

        # Extract filename from URL or path
        if image_path.startswith("/data/"):
            image_filename = image_path.split("/")[-1]
        else:
            image_filename = Path(image_path).name

        for ann in task["annotations"]:
            if not ann.get("result"):
                continue

            # Group results by their bounding box coordinates (to link labels with choices)
            bbox_groups: dict[tuple, dict] = {}

            for r in ann["result"]:
                val = r.get("value", {})
                # Create a key from coordinates
                bbox_key = (
                    round(val.get("x", 0), 2),
                    round(val.get("y", 0), 2),
                    round(val.get("width", 0), 2),
                    round(val.get("height", 0), 2),
                )

                if bbox_key not in bbox_groups:
                    bbox_groups[bbox_key] = {
                        "bbox": bbox_key,
                        "label": None,
                        "attributes": {},
                        "original_width": r.get("original_width"),
                        "original_height": r.get("original_height"),
                    }

                if r["type"] == "rectanglelabels":
                    labels = val.get("rectanglelabels", [])
                    if labels:
                        bbox_groups[bbox_key]["label"] = labels[0]
                elif r["type"] == "choices":
                    category = r.get("from_name", "unknown")
                    choices = val.get("choices", [])
                    if choices:
                        bbox_groups[bbox_key]["attributes"][category] = choices[0]

            # Add valid annotations
            for group in bbox_groups.values():
                if group["label"]:
                    annotations.append({
                        "image_filename": image_filename,
                        "bbox": group["bbox"],
                        "label": group["label"],
                        "attributes": group["attributes"],
                        "original_width": group["original_width"],
                        "original_height": group["original_height"],
                    })

    return annotations


def crop_and_save(
    annotation: dict,
    images_dir: Path,
    output_dir: Path,
    padding_ratio: float = 0.15,
) -> dict | None:
    """Crop bounding box from image and save to output directory."""
    image_filename = annotation["image_filename"]

    # Try to find the image file
    image_path = None
    for pattern in [image_filename, f"*{image_filename}", f"*/*{image_filename}"]:
        matches = list(images_dir.glob(pattern))
        if matches:
            image_path = matches[0]
            break

    if not image_path or not image_path.exists():
        logger.warning(f"Image not found: {image_filename}")
        return None

    try:
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")

        img_width, img_height = image.size
        x_pct, y_pct, w_pct, h_pct = annotation["bbox"]

        # Convert percentage to pixels
        x = (x_pct / 100) * img_width
        y = (y_pct / 100) * img_height
        w = (w_pct / 100) * img_width
        h = (h_pct / 100) * img_height

        # Add padding
        pad_x = w * padding_ratio
        pad_y = h * padding_ratio

        left = max(0, x - pad_x)
        top = max(0, y - pad_y)
        right = min(img_width, x + w + pad_x)
        bottom = min(img_height, y + h + pad_y)

        crop = image.crop((left, top, right, bottom))

        # Generate unique filename
        crop_filename = f"{image_path.stem}_{int(x)}_{int(y)}_{int(w)}_{int(h)}.png"
        crop_path = output_dir / "crops" / crop_filename

        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(crop_path)

        return {
            "crop_filename": crop_filename,
            "label": annotation["label"],
            "attributes": annotation["attributes"],
        }

    except Exception as e:
        logger.error(f"Error processing {image_filename}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Prepare classifier dataset from Label Studio export")
    parser.add_argument("--export", type=Path, required=True, help="Path to Label Studio JSON export")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing source images")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for dataset")
    parser.add_argument("--padding", type=float, default=0.15, help="Padding ratio around bounding boxes")
    args = parser.parse_args()

    if not args.export.exists():
        logger.error(f"Export file not found: {args.export}")
        return

    # Clean output directory
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    logger.info(f"Parsing Label Studio export: {args.export}")
    annotations = parse_label_studio_export(args.export)
    logger.info(f"Found {len(annotations)} annotations")

    # Process annotations
    dataset = []
    for ann in annotations:
        result = crop_and_save(ann, args.images_dir, args.output_dir, args.padding)
        if result:
            dataset.append(result)

    logger.info(f"Successfully processed {len(dataset)} crops")

    # Save dataset manifest
    manifest_path = args.output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved manifest to {manifest_path}")

    # Print statistics
    label_counts = defaultdict(int)
    attr_counts = defaultdict(lambda: defaultdict(int))

    for item in dataset:
        label_counts[item["label"]] += 1
        for attr_name, attr_value in item["attributes"].items():
            attr_counts[attr_name][attr_value] += 1

    print("\n=== Dataset Statistics ===")
    print(f"Total crops: {len(dataset)}")
    print("\nLabels:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    print("\nAttributes:")
    for attr_name, values in sorted(attr_counts.items()):
        print(f"  {attr_name}:")
        for value, count in sorted(values.items(), key=lambda x: -x[1]):
            print(f"    {value}: {count}")


if __name__ == "__main__":
    main()
