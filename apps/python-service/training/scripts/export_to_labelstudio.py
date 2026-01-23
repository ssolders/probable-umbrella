#!/usr/bin/env python3
"""
Generate Label Studio import file for images.

Usage:
    # Local storage mode (configure Label Studio local storage first):
    python export_to_labelstudio.py --images-dir ../images --local-storage --output ../labelstudio_import.json

    # File URL mode (no upload needed, uses absolute file paths):
    python export_to_labelstudio.py --images-dir ../images --file-url --output ../labelstudio_import.json

    # Upload mode (requires uploading images to Label Studio):
    python export_to_labelstudio.py --images-dir ../images --output ../labelstudio_import.json

    # With existing YOLO labels as predictions:
    python export_to_labelstudio.py --images-dir ../images --labels-dir ../labels --local-storage --output ../labelstudio_import.json
"""

import argparse
import json
from pathlib import Path


# Classes matching annotations_schema.xml RectangleLabels
CLASSES = [
    "outlet",               # 0 - Uttag
    "appliance_connection", # 1 - Apparatanslutning
    "switch",               # 2 - Brytare
    "light",                # 3 - Belysning
    "junction_box",         # 4 - Kopplingsdosa
    "distribution_board",   # 5 - Elcentral
    "communication",        # 6 - Kommunikation (data, tele, TV)
    "safety",               # 7 - Säkerhet (brandvarnare, nödbrytare)
    "other",                # 8 - Övrigt
]


def create_labelstudio_import(
    images_dir: str,
    labels_dir: str | None = None,
    output_file: str = "labelstudio_import.json",
    use_local_storage: bool = False,
    use_file_url: bool = False,
    base_path: str | None = None,
):
    """
    Create Label Studio import JSON for images.

    Args:
        images_dir: Directory containing images to import
        labels_dir: Optional directory with YOLO labels (for pre-annotations)
        output_file: Output JSON file path
        use_local_storage: Use Label Studio local storage paths
        use_file_url: Use file:// URLs with absolute paths
        base_path: Base path prefix for file:// URLs (for Docker container paths)
    """
    images_path = Path(images_dir).resolve()
    labels_path = Path(labels_dir) if labels_dir else None

    tasks = []

    for img_path in sorted(images_path.glob("*.png")):
        # Determine image reference format
        if use_file_url:
            if base_path:
                image_ref = f"file://{base_path}/images/{img_path.name}"
            else:
                image_ref = f"file://{img_path}"
        elif use_local_storage:
            image_ref = f"/data/local-files/?d={img_path.name}"
        else:
            image_ref = img_path.name

        task = {"image": image_ref}

        # Add pre-annotations if labels exist
        if labels_path:
            label_path = labels_path / f"{img_path.stem}.txt"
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

                            # Convert YOLO format (normalized center) to Label Studio (percentage top-left)
                            x = (x_center - width / 2) * 100
                            y = (y_center - height / 2) * 100
                            w = width * 100
                            h = height * 100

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
                        "model_version": "yolo_import",
                        "result": annotations
                    }]

        tasks.append(task)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    print(f"Created {output_file} with {len(tasks)} tasks")

    if use_file_url:
        print(f"\nUsing file:// URLs - no image upload needed")
        print(f"Label Studio must have LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true")
        print(f"\nSteps:")
        print(f"1. Create a new project in Label Studio")
        print(f"2. Go to Settings > Labeling Interface, paste reference/annotations_schema.xml")
        print(f"3. Import {output_file}")
    elif use_local_storage:
        print(f"\nUsing local storage paths - configure local storage first")
        print(f"\nSteps:")
        print(f"1. In Label Studio, go to Settings > Cloud Storage > Add Source Storage")
        print(f"2. Choose 'Local files', set path to: {images_path}")
        print(f"3. Go to Settings > Labeling Interface, paste reference/annotations_schema.xml")
        print(f"4. Import {output_file}")
    else:
        print(f"\nUpload mode - images must be uploaded to Label Studio")
        print(f"\nSteps:")
        print(f"1. Create a new project in Label Studio")
        print(f"2. Go to Settings > Labeling Interface, paste reference/annotations_schema.xml")
        print(f"3. Upload images from: {images_path}")
        print(f"4. Import {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate Label Studio import file")
    parser.add_argument("--images-dir", "-i", required=True, help="Directory containing images")
    parser.add_argument("--labels-dir", "-l", default=None, help="Optional: Directory with YOLO labels")
    parser.add_argument("--output", "-o", default="labelstudio_import.json", help="Output JSON file")
    parser.add_argument("--local-storage", action="store_true", help="Use Label Studio local storage paths")
    parser.add_argument("--file-url", action="store_true", help="Use file:// URLs (requires LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true)")
    parser.add_argument("--base-path", default=None, help="Base path prefix for file:// URLs (e.g., /label-studio/data for Docker)")

    args = parser.parse_args()

    create_labelstudio_import(
        args.images_dir,
        args.labels_dir,
        args.output,
        use_local_storage=args.local_storage,
        use_file_url=args.file_url,
        base_path=args.base_path,
    )


if __name__ == "__main__":
    main()
