#!/usr/bin/env python3
"""
Clean up Label Studio YOLO export to keep only main object classes.

Label Studio exports all label types as classes. This script filters
to keep only the 9 main object detection classes and remaps their IDs.
"""

import argparse
from pathlib import Path

# Main object classes we want to keep (in desired order)
TARGET_CLASSES = [
    "outlet",               # 0
    "appliance_connection", # 1
    "switch",               # 2
    "light",                # 3
    "junction_box",         # 4
    "distribution_board",   # 5
    "communication",        # 6
    "safety",               # 7
    "other",                # 8
]


def build_class_mapping(classes_file: Path) -> dict[int, int]:
    """
    Build mapping from exported class IDs to target class IDs.

    Returns dict mapping old_id -> new_id, or None if class should be filtered out.
    """
    with open(classes_file) as f:
        exported_classes = [line.strip() for line in f.readlines()]

    mapping = {}
    for old_id, class_name in enumerate(exported_classes):
        if class_name in TARGET_CLASSES:
            new_id = TARGET_CLASSES.index(class_name)
            mapping[old_id] = new_id
            print(f"  {old_id}: {class_name} -> {new_id}")

    return mapping


def cleanup_labels(labels_dir: Path, mapping: dict[int, int]):
    """Remap class IDs in all label files."""

    label_files = list(labels_dir.glob("*.txt"))
    label_files = [f for f in label_files if f.name != "classes.txt"]

    total_kept = 0
    total_filtered = 0

    for label_file in label_files:
        with open(label_file) as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                old_class_id = int(parts[0])
                if old_class_id in mapping:
                    new_class_id = mapping[old_class_id]
                    parts[0] = str(new_class_id)
                    new_lines.append(" ".join(parts) + "\n")
                    total_kept += 1
                else:
                    total_filtered += 1

        with open(label_file, 'w') as f:
            f.writelines(new_lines)

    print(f"\nProcessed {len(label_files)} label files")
    print(f"  Kept: {total_kept} annotations")
    print(f"  Filtered: {total_filtered} annotations")


def write_classes_file(labels_dir: Path):
    """Write clean classes.txt with only target classes."""

    classes_file = labels_dir / "classes.txt"
    with open(classes_file, 'w') as f:
        for class_name in TARGET_CLASSES:
            f.write(f"{class_name}\n")

    print(f"\nWrote {classes_file} with {len(TARGET_CLASSES)} classes")


def main():
    parser = argparse.ArgumentParser(description="Clean up Label Studio YOLO export")
    parser.add_argument("--labels-dir", "-l",
                        default=Path(__file__).parent.parent / "labels",
                        help="Directory containing label files")

    args = parser.parse_args()
    labels_dir = Path(args.labels_dir)

    classes_file = labels_dir / "classes.txt"
    if not classes_file.exists():
        print(f"Error: {classes_file} not found")
        return

    print("Building class mapping...")
    mapping = build_class_mapping(classes_file)

    if not mapping:
        print("Error: No target classes found in export")
        return

    print(f"\nCleaning up labels in {labels_dir}...")
    cleanup_labels(labels_dir, mapping)

    write_classes_file(labels_dir)

    print("\nDone! Labels are now ready for YOLO training.")


if __name__ == "__main__":
    main()
