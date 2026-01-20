#!/usr/bin/env python3
"""Convert YOLO labels to Label Studio format for re-importing."""

import json
from pathlib import Path


# Class names from classes.txt
CLASSES = [
    "1-VÄGSUTTAG", "2-VÄGSUTTAG", "2-VÄGSUTTAG INFÄLLT", "3N/16A CEE-UTTAG",
    "4-VÄGSUTTAG", "B BÄNKUTTAG", "BK BASKETKORG", "BL SENSORBLANDARE",
    "DA DÖRRAUTOMATIK", "DM DISKMASKIN", "F FUKTGIVARE", "F SPISFLÄKT",
    "G1 GOLVBOX", "H HÖGTALARE", "HL HANDLAMPA", "HT HÅRTORK", "JA JALUSI",
    "K KOPPLINGSDOSA", "K KYL", "KM KAFFEMASKIN", "M MIKRO", "MN1 MANÖVERNISCH",
    "NBD NÖDBRYTDON", "OZ OZONGENERATOR", "P SMARTLOCK", "PX PERILEX SPIS",
    "RV RIDÅVÄRMARE", "S SMARTLOCK", "S STÄD", "SK SKOTTKLOCKA", "SRV STYRBOX",
    "SU SERVICEUTTAG", "T TEMPGIVARE", "T TIMERUTTAG", "TM TVÄTTMASKIN",
    "TT TORKTUMLARE", "VU 2-VÄGSUTTAG"
]


def yolo_to_labelstudio(
    images_dir: str = "tiles",
    labels_dir: str = "labeled_data/labels",
    output_file: str = "labelstudio_import.json",
    image_url_prefix: str = "/data/local-files/?d="
):
    """
    Convert YOLO format labels to Label Studio JSON format.

    Args:
        images_dir: Directory with tile images (the NEW overlapping ones)
        labels_dir: Directory with YOLO label files (existing labels)
        output_file: Output JSON file for Label Studio import
        image_url_prefix: URL prefix for images in Label Studio
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)

    tasks = []

    for img_path in sorted(images_path.glob("*.png")):
        label_path = labels_path / f"{img_path.stem}.txt"

        # Build the task
        task = {
            "data": {
                "image": f"{image_url_prefix}{img_path.absolute()}"
            },
            "predictions": []
        }

        # Parse YOLO labels if they exist
        annotations = []
        if label_path.exists():
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # Convert YOLO (center, normalized) to Label Studio (top-left, percentage)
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
                            "from_name": "label",
                            "to_name": "image",
                            "original_width": 627,  # Overlapping tile width
                            "original_height": 393,  # Overlapping tile height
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
            task["predictions"].append({
                "model_version": "yolo_import",
                "result": annotations
            })

        tasks.append(task)

    # Write output
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(tasks)} tasks to {output_file}")
    print(f"Tasks with annotations: {sum(1 for t in tasks if t['predictions'])}")


if __name__ == "__main__":
    yolo_to_labelstudio()
    print("\nTo import into Label Studio:")
    print("1. Create a new project or use existing")
    print("2. Go to Settings → Cloud Storage → Add Source Storage")
    print("3. Choose 'Local files' and set the path to your tiles directory")
    print("4. Go to project → Import → Upload 'labelstudio_import.json'")
    print("5. The pre-annotations will appear as predictions to review/adjust")
