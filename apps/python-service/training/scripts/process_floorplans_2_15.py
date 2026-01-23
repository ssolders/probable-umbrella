#!/usr/bin/env python3
"""
Process floorplans 2-15: tile, generate import JSON, and setup Label Studio.

Usage:
    python process_floorplans_2_15.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env
load_dotenv(Path(__file__).parent / ".env")

# Import from sibling scripts
from tile_image import tile_image_grid
from setup_labelstudio import create_project, DEFAULT_URL, DEFAULT_API_KEY

import requests

# Paths
TRAINING_DIR = Path(__file__).parent.parent
FLOORPLANS_DIR = TRAINING_DIR / "reference" / "floorplans"
IMAGES_DIR = TRAINING_DIR / "images_fp2_15"
SCHEMA_PATH = TRAINING_DIR / "reference" / "annotations_schema.xml"

# Tiling settings
COLS = 5
ROWS = 5
OVERLAP = 100


def tile_floorplans_2_to_15():
    """Tile floorplans 2-15 into dedicated directory."""

    # Clear and create output directory
    if IMAGES_DIR.exists():
        for f in IMAGES_DIR.glob("*.png"):
            f.unlink()
        for f in IMAGES_DIR.glob("*.txt"):
            f.unlink()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    all_tiles = []

    for n in range(2, 16):  # 2 to 15 inclusive
        floorplan = FLOORPLANS_DIR / f"floorplan_{n}.png"

        if not floorplan.exists():
            print(f"Warning: {floorplan.name} not found, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"Processing: {floorplan.name}")
        print('='*60)

        tiles = tile_image_grid(
            str(floorplan),
            str(IMAGES_DIR),
            cols=COLS,
            rows=ROWS,
            overlap=OVERLAP,
        )
        all_tiles.extend(tiles)

    print(f"\n{'='*60}")
    print(f"Total: {len(all_tiles)} tiles created")
    print('='*60)

    return all_tiles


def generate_import_json():
    """Generate Label Studio import JSON."""

    images = sorted(IMAGES_DIR.glob("*.png"))

    tasks = []
    for img in images:
        tasks.append({
            "image": f"/data/local-files/?d=images_fp2_15/{img.name}"
        })

    output_path = TRAINING_DIR / "labelstudio_import_fp2_15.json"
    with open(output_path, 'w') as f:
        json.dump(tasks, f, indent=2)

    print(f"\nGenerated {output_path} with {len(tasks)} tasks")
    return output_path


def setup_project_and_storage():
    """Create Label Studio project with local storage."""

    if not DEFAULT_API_KEY:
        print("\nError: LABEL_STUDIO_API_KEY not set in scripts/.env")
        return None

    # Load schema
    with open(SCHEMA_PATH) as f:
        label_config = f.read()

    # Create project
    response = requests.post(
        f"{DEFAULT_URL}/api/projects",
        headers={"Authorization": f"Token {DEFAULT_API_KEY}"},
        json={
            "title": "floorplans 2-15",
            "label_config": label_config,
        }
    )
    response.raise_for_status()
    project_id = response.json()["id"]
    print(f"\nCreated project 'floorplans 2-15' (ID: {project_id})")

    # Setup local storage pointing to images_fp2_15
    storage_path = "/label-studio/data/images_fp2_15"
    response = requests.post(
        f"{DEFAULT_URL}/api/storages/localfiles",
        headers={"Authorization": f"Token {DEFAULT_API_KEY}"},
        json={
            "project": project_id,
            "title": "Floorplans 2-15 Tiles",
            "path": storage_path,
            "use_blob_urls": True,
            "regex_filter": ".*\\.png$",
        }
    )
    response.raise_for_status()
    storage_id = response.json()["id"]
    print(f"Created local storage (ID: {storage_id}) at {storage_path}")

    # Sync storage
    response = requests.post(
        f"{DEFAULT_URL}/api/storages/localfiles/{storage_id}/sync",
        headers={"Authorization": f"Token {DEFAULT_API_KEY}"},
    )
    response.raise_for_status()
    print(f"Synced storage, imported tasks")

    print(f"\nSetup complete!")
    print(f"Open: {DEFAULT_URL}/projects/{project_id}")

    return project_id


def main():
    print("Processing floorplans 2-15")
    print(f"Output directory: {IMAGES_DIR}")
    print()

    # Step 1: Tile floorplans
    tiles = tile_floorplans_2_to_15()

    if not tiles:
        print("No tiles created!")
        return

    # Step 2: Generate import JSON
    generate_import_json()

    # Step 3: Setup Label Studio
    try:
        setup_project_and_storage()
    except requests.exceptions.HTTPError as e:
        print(f"API Error: {e}")
        print(f"Response: {e.response.text}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
