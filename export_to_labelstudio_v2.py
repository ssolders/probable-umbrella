#!/usr/bin/env python3
"""Convert YOLO labels to Label Studio format with base64 embedded images."""

import json
import base64
from pathlib import Path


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


def yolo_to_labelstudio_with_images(
    images_dir: str = "tiles",
    labels_dir: str = "labeled_data/labels",
    output_file: str = "labelstudio_import_with_images.json"
):
    """Export with image filenames for direct upload."""
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)

    tasks = []

    for img_path in sorted(images_path.glob("*.png")):
        label_path = labels_path / f"{img_path.stem}.txt"

        # Use relative path that Label Studio can resolve after upload
        task = {
            "image": img_path.name,  # Just the filename
            "predictions": []
        }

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
                            "from_name": "label",
                            "to_name": "image",
                            "original_width": 627,
                            "original_height": 393,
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

    print(f"Exported {len(tasks)} tasks to {output_file}")
    print(f"\nNext steps:")
    print(f"1. In Label Studio, create/open your project")
    print(f"2. Click 'Import'")
    print(f"3. Upload ALL images from: {images_path.absolute()}")
    print(f"4. Then upload: {output_file}")
    print(f"5. Label Studio will match images to annotations by filename")


if __name__ == "__main__":
    yolo_to_labelstudio_with_images()
