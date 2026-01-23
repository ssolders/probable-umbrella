#!/usr/bin/env python3
"""
Process all floorplans: tile, generate import JSON, and setup Label Studio.

Usage:
    python process_all_floorplans.py                    # Process all, create new project
    python process_all_floorplans.py --project-id 2    # Process all, sync to existing project
    python process_all_floorplans.py --tiles-only      # Only tile images, skip Label Studio setup
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env
load_dotenv(Path(__file__).parent / ".env")

# Import from sibling scripts
from tile_image import tile_image_grid
from export_to_labelstudio import create_labelstudio_import
from setup_labelstudio import (
    create_project,
    setup_local_storage,
    sync_storage,
    DEFAULT_URL,
    DEFAULT_API_KEY,
)

# Paths relative to training directory
TRAINING_DIR = Path(__file__).parent.parent
FLOORPLANS_DIR = TRAINING_DIR / "reference" / "floorplans"
IMAGES_DIR = TRAINING_DIR / "images"
IMPORT_JSON = TRAINING_DIR / "labelstudio_import.json"

# Default tiling settings
DEFAULT_COLS = 5
DEFAULT_ROWS = 5
DEFAULT_OVERLAP = 100


def tile_all_floorplans(cols: int, rows: int, overlap: int, clear_existing: bool = True):
    """Tile all floorplans in the floorplans directory."""

    floorplans = sorted(FLOORPLANS_DIR.glob("floorplan_*.png"))

    if not floorplans:
        print(f"No floorplans found in {FLOORPLANS_DIR}")
        return []

    print(f"Found {len(floorplans)} floorplans to process")
    print(f"Tiling settings: {cols}x{rows} grid, {overlap}px overlap")
    print()

    # Clear existing tiles if requested
    if clear_existing and IMAGES_DIR.exists():
        existing_tiles = list(IMAGES_DIR.glob("*.png"))
        if existing_tiles:
            print(f"Clearing {len(existing_tiles)} existing tiles...")
            for tile in existing_tiles:
                tile.unlink()
            # Also remove metadata files
            for meta in IMAGES_DIR.glob("*_metadata.txt"):
                meta.unlink()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    all_tiles = []
    for floorplan in floorplans:
        print(f"\n{'='*60}")
        print(f"Processing: {floorplan.name}")
        print('='*60)

        tiles = tile_image_grid(
            str(floorplan),
            str(IMAGES_DIR),
            cols=cols,
            rows=rows,
            overlap=overlap,
        )
        all_tiles.extend(tiles)

    print(f"\n{'='*60}")
    print(f"Total: {len(all_tiles)} tiles created from {len(floorplans)} floorplans")
    print('='*60)

    return all_tiles


def generate_import_json():
    """Generate Label Studio import JSON for all tiles."""

    print(f"\nGenerating Label Studio import JSON...")

    create_labelstudio_import(
        images_dir=str(IMAGES_DIR),
        labels_dir=None,
        output_file=str(IMPORT_JSON),
        use_local_storage=True,
        use_file_url=False,
        base_path=None,
    )


def setup_labelstudio_project(project_id: int | None = None, title: str = "Floorplan Annotation"):
    """Setup or sync Label Studio project."""

    if not DEFAULT_API_KEY:
        print("\nError: LABEL_STUDIO_API_KEY not set in scripts/.env")
        print("Skipping Label Studio setup. Run manually:")
        print("  python scripts/setup_labelstudio.py --api-key YOUR_KEY")
        return None

    print(f"\nSetting up Label Studio project...")

    try:
        if project_id:
            # Sync existing project
            print(f"Syncing to existing project (ID: {project_id})")
            storage_id = setup_local_storage(DEFAULT_API_KEY, DEFAULT_URL, project_id)
            sync_storage(DEFAULT_API_KEY, DEFAULT_URL, storage_id)
            return project_id
        else:
            # Create new project
            project_id = create_project(DEFAULT_API_KEY, DEFAULT_URL, title)
            storage_id = setup_local_storage(DEFAULT_API_KEY, DEFAULT_URL, project_id)
            sync_storage(DEFAULT_API_KEY, DEFAULT_URL, storage_id)

            print(f"\nSetup complete!")
            print(f"Open: {DEFAULT_URL}/projects/{project_id}")
            return project_id

    except Exception as e:
        print(f"Error setting up Label Studio: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Process all floorplans for annotation")
    parser.add_argument("--cols", "-c", type=int, default=DEFAULT_COLS, help=f"Grid columns (default: {DEFAULT_COLS})")
    parser.add_argument("--rows", "-r", type=int, default=DEFAULT_ROWS, help=f"Grid rows (default: {DEFAULT_ROWS})")
    parser.add_argument("--overlap", "-o", type=int, default=DEFAULT_OVERLAP, help=f"Tile overlap in pixels (default: {DEFAULT_OVERLAP})")
    parser.add_argument("--project-id", "-p", type=int, help="Existing project ID (skips project creation)")
    parser.add_argument("--title", "-t", default="Floorplan Annotation", help="Project title (for new projects)")
    parser.add_argument("--tiles-only", action="store_true", help="Only tile images, skip Label Studio setup")
    parser.add_argument("--no-clear", action="store_true", help="Don't clear existing tiles before processing")

    args = parser.parse_args()

    # Step 1: Tile all floorplans
    tiles = tile_all_floorplans(
        cols=args.cols,
        rows=args.rows,
        overlap=args.overlap,
        clear_existing=not args.no_clear,
    )

    if not tiles:
        return

    # Step 2: Generate import JSON
    generate_import_json()

    # Step 3: Setup Label Studio (unless tiles-only)
    if not args.tiles_only:
        setup_labelstudio_project(
            project_id=args.project_id,
            title=args.title,
        )
    else:
        print("\nTiles-only mode: Skipping Label Studio setup")
        print(f"Import JSON ready at: {IMPORT_JSON}")


if __name__ == "__main__":
    main()
