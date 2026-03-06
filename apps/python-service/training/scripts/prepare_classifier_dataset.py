#!/usr/bin/env python3
"""
Prepare a dataset for training a raw_code classifier from Label Studio exports.

This script:
1. Reads Label Studio JSON export(s)
2. For each annotation with a raw_code, extracts an expanded crop (1.5-2x)
   around the detection bounding box
3. Filters to only valid letter codes from the known vocabulary
4. Saves crops organized by class label for classifier training
5. Generates synthetic augmented samples for rare classes

Usage:
    python prepare_classifier_dataset.py \
        --exports path/to/export1.json path/to/export2.json \
        --images-dir path/to/images \
        --output-dir path/to/classifier_dataset \
        --expansion 1.8
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Valid raw_code vocabulary (letter codes only, no heights/phase strings)
VALID_CODES = {
    "K", "F", "K/F", "KF", "U", "H", "DM", "M", "KM", "C",
    "TM", "TT", "TS", "HT", "S", "SU", "RS", "BL", "B", "EA",
    "HL", "FB", "GU", "TU", "VU", "UT", "BIL", "VP", "VVB", "CP",
    "DA", "JA", "PX", "L", "T", "TV", "TEL", "LAN", "RJ45", "RJ",
    "N", "NV", "P", "RV",
}


def normalize_code(raw: str) -> str | None:
    """Normalize a raw_code string. Returns None if not a valid letter code."""
    cleaned = raw.strip().upper()
    # Skip entries that are heights, phase strings, etc.
    if any(c.isdigit() for c in cleaned) and not cleaned.startswith("RJ"):
        return None
    if "ÖFG" in cleaned or "OFG" in cleaned:
        return None
    if "/" in cleaned and cleaned not in ("K/F",):
        return None
    # Normalize KF -> K/F for matching, but use KF for filesystem safety
    if cleaned == "KF":
        cleaned = "K/F"
    if cleaned in VALID_CODES:
        # Replace / with _ for filesystem safety in directory names
        return cleaned.replace("/", "_")
    return None


def parse_exports(export_paths: list[Path]) -> list[dict]:
    """Parse multiple Label Studio JSON exports and extract annotations with raw_code."""
    annotations = []

    for export_path in export_paths:
        with open(export_path) as f:
            data = json.load(f)

        for task in data:
            if not task.get("annotations"):
                continue

            image_path = task.get("data", {}).get("image", "")
            if not image_path:
                continue

            if image_path.startswith("/data/"):
                image_filename = image_path.split("/")[-1]
            else:
                image_filename = Path(image_path).name

            for ann in task["annotations"]:
                if not ann.get("result"):
                    continue

                # Group results by bounding box ID
                bbox_groups: dict[str, dict] = {}

                for r in ann["result"]:
                    result_id = r.get("id", "")
                    val = r.get("value", {})

                    if result_id not in bbox_groups:
                        bbox_groups[result_id] = {
                            "bbox": None,
                            "raw_code": None,
                            "label": None,
                            "original_width": r.get("original_width"),
                            "original_height": r.get("original_height"),
                        }

                    if r["type"] == "rectanglelabels":
                        labels = val.get("rectanglelabels", [])
                        if labels:
                            bbox_groups[result_id]["label"] = labels[0]
                        bbox_groups[result_id]["bbox"] = (
                            val.get("x", 0),
                            val.get("y", 0),
                            val.get("width", 0),
                            val.get("height", 0),
                        )

                    elif r.get("from_name") == "raw_code":
                        # Handle both choices and textarea types
                        choices = val.get("choices", [])
                        text = val.get("text", [])
                        if choices:
                            bbox_groups[result_id]["raw_code"] = choices[0]
                        elif text:
                            bbox_groups[result_id]["raw_code"] = text[0]
                        # Also store bbox from this result if not already set
                        if bbox_groups[result_id]["bbox"] is None:
                            bbox_groups[result_id]["bbox"] = (
                                val.get("x", 0),
                                val.get("y", 0),
                                val.get("width", 0),
                                val.get("height", 0),
                            )

                for group in bbox_groups.values():
                    if group["bbox"] and group["raw_code"]:
                        code = normalize_code(group["raw_code"])
                        if code:
                            annotations.append({
                                "image_filename": image_filename,
                                "bbox": group["bbox"],
                                "raw_code": code,
                                "label": group.get("label", "unknown"),
                                "original_width": group["original_width"],
                                "original_height": group["original_height"],
                            })

    return annotations


def extract_crop(
    annotation: dict,
    images_dirs: list[Path],
    expansion: float = 1.8,
) -> Image.Image | None:
    """Extract an expanded crop around the detection bounding box."""
    image_filename = annotation["image_filename"]

    image_path = None
    for images_dir in images_dirs:
        for pattern in [image_filename, f"*{image_filename}", f"**/{image_filename}"]:
            matches = list(images_dir.glob(pattern))
            if matches:
                image_path = matches[0]
                break
        if image_path:
            break

    if not image_path or not image_path.exists():
        return None

    try:
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")

        img_w, img_h = image.size
        x_pct, y_pct, w_pct, h_pct = annotation["bbox"]

        # Convert percentage to pixels
        x = (x_pct / 100) * img_w
        y = (y_pct / 100) * img_h
        w = (w_pct / 100) * img_w
        h = (h_pct / 100) * img_h

        # Center of detection
        cx, cy = x + w / 2, y + h / 2

        # Expand crop
        crop_size = max(w, h) * expansion
        half = crop_size / 2

        left = max(0, cx - half)
        top = max(0, cy - half)
        right = min(img_w, cx + half)
        bottom = min(img_h, cy + half)

        crop = image.crop((left, top, right, bottom))
        return crop

    except Exception as e:
        logger.error("Error cropping %s: %s", image_filename, e)
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Prepare raw_code classifier dataset from Label Studio exports"
    )
    parser.add_argument(
        "--exports", type=Path, nargs="+", required=True,
        help="Path(s) to Label Studio JSON export files"
    )
    parser.add_argument(
        "--images-dirs", type=Path, nargs="+", required=True,
        help="Director(ies) containing source images"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output directory for dataset"
    )
    parser.add_argument(
        "--expansion", type=float, default=1.8,
        help="Expansion factor around detection bbox (default: 1.8)"
    )
    parser.add_argument(
        "--crop-size", type=int, default=128,
        help="Resize crops to this size (default: 128)"
    )
    args = parser.parse_args()

    for p in args.exports:
        if not p.exists():
            logger.error("Export not found: %s", p)
            return

    logger.info("Parsing %d export file(s)", len(args.exports))
    annotations = parse_exports(args.exports)
    logger.info("Found %d annotations with valid raw_code", len(annotations))

    # Create output directory structure: output_dir/train/{code}/
    train_dir = args.output_dir / "train"
    val_dir = args.output_dir / "val"

    # Also create "none" class directory
    for split_dir in [train_dir, val_dir]:
        split_dir.mkdir(parents=True, exist_ok=True)

    # Extract crops
    code_counts: Counter = Counter()
    crops_by_code: dict[str, list[tuple[Image.Image, str]]] = defaultdict(list)
    skipped = 0

    for ann in annotations:
        crop = extract_crop(ann, args.images_dirs, args.expansion)
        if crop is None:
            skipped += 1
            continue

        code = ann["raw_code"]
        code_counts[code] += 1

        # Resize to target size
        crop = crop.resize((args.crop_size, args.crop_size), Image.LANCZOS)

        filename = f"{ann['image_filename'].replace('.png', '')}_{int(ann['bbox'][0])}_{int(ann['bbox'][1])}.png"
        crops_by_code[code].append((crop, filename))

    logger.info("Extracted %d crops (%d skipped)", sum(code_counts.values()), skipped)

    # Split into train/val (80/20) and save
    for code, items in crops_by_code.items():
        # Create class directories
        (train_dir / code).mkdir(exist_ok=True)
        (val_dir / code).mkdir(exist_ok=True)

        split_idx = max(1, int(len(items) * 0.8))
        train_items = items[:split_idx]
        val_items = items[split_idx:]

        for crop, filename in train_items:
            crop.save(train_dir / code / filename)
        for crop, filename in val_items:
            crop.save(val_dir / code / filename)

    # Save manifest with class labels
    class_labels = sorted(crops_by_code.keys())
    # Add "none" class
    class_labels = ["none"] + class_labels
    manifest = {
        "class_labels": class_labels,
        "num_classes": len(class_labels),
        "crop_size": args.crop_size,
        "expansion": args.expansion,
        "code_counts": dict(code_counts.most_common()),
    }
    manifest_path = args.output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Saved manifest to %s", manifest_path)

    # Print statistics
    print("\n=== Dataset Statistics ===")
    print(f"Total crops: {sum(code_counts.values())}")
    print(f"Classes: {len(class_labels)} (including 'none')")
    print("\nCode distribution:")
    for code, count in code_counts.most_common():
        print(f"  {code}: {count}")


if __name__ == "__main__":
    main()
