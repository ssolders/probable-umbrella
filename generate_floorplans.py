#!/usr/bin/env python3
"""
Generate synthetic floorplan training data with random symbol placements.
Creates tiles and Label Studio import files.
"""

import os
import json
import random
import uuid
from pathlib import Path
from PIL import Image

# Paths
SYMBOLS_DIR = Path.home() / "Desktop" / "symbols"
FLOORPLAN_PATH = Path.home() / "Downloads" / "generic_floorplan.png"
OUTPUT_DIR = Path(__file__).parent / "output"

# Configuration
NUM_FLOORPLANS = 10
SYMBOLS_PER_FLOORPLAN = 15
TILE_SIZE = 256
TILE_OVERLAP = 64  # Overlap to ensure symbols at edges are captured

# Create output directories
OUTPUT_DIR.mkdir(exist_ok=True)
(OUTPUT_DIR / "floorplans").mkdir(exist_ok=True)
(OUTPUT_DIR / "tiles").mkdir(exist_ok=True)
(OUTPUT_DIR / "label_studio").mkdir(exist_ok=True)


def load_symbols():
    """Load all symbol images from the symbols directory."""
    symbols = {}
    for symbol_path in SYMBOLS_DIR.glob("*.png"):
        symbol_name = symbol_path.stem
        img = Image.open(symbol_path).convert("RGBA")
        symbols[symbol_name] = img
    return symbols


def place_symbols_on_floorplan(floorplan, symbols, num_symbols=15):
    """
    Place random symbols at random positions on the floorplan.
    Returns the composite image and list of annotations.
    """
    # Create a copy of the floorplan
    result = floorplan.copy().convert("RGBA")
    fp_width, fp_height = result.size

    annotations = []
    symbol_names = list(symbols.keys())

    # Track placed positions to avoid too much overlap
    placed_positions = []

    for _ in range(num_symbols):
        # Pick a random symbol
        symbol_name = random.choice(symbol_names)
        symbol = symbols[symbol_name]

        # Scale symbol to reasonable size (30-60 pixels)
        scale = random.uniform(0.3, 0.6)
        new_width = int(symbol.width * scale)
        new_height = int(symbol.height * scale)

        # Ensure minimum size
        new_width = max(20, min(new_width, 80))
        new_height = max(20, min(new_height, 80))

        scaled_symbol = symbol.resize((new_width, new_height), Image.LANCZOS)

        # Random rotation (0, 90, 180, 270 degrees)
        rotation = random.choice([0, 90, 180, 270])
        if rotation != 0:
            scaled_symbol = scaled_symbol.rotate(rotation, expand=True)

        # Find position (with some margin from edges)
        margin = 50
        max_attempts = 50

        for _ in range(max_attempts):
            x = random.randint(margin, fp_width - scaled_symbol.width - margin)
            y = random.randint(margin, fp_height - scaled_symbol.height - margin)

            # Check if too close to existing symbols
            too_close = False
            for px, py, pw, ph in placed_positions:
                if (abs(x - px) < (pw + scaled_symbol.width) / 2 and
                    abs(y - py) < (ph + scaled_symbol.height) / 2):
                    too_close = True
                    break

            if not too_close:
                break

        # Paste the symbol
        result.paste(scaled_symbol, (x, y), scaled_symbol)

        # Store annotation
        annotations.append({
            "label": symbol_name,
            "x": x,
            "y": y,
            "width": scaled_symbol.width,
            "height": scaled_symbol.height,
            "rotation": rotation
        })

        placed_positions.append((x, y, scaled_symbol.width, scaled_symbol.height))

    # Convert back to RGB
    background = Image.new("RGB", result.size, (255, 255, 255))
    background.paste(result, mask=result.split()[3])

    return background, annotations


def create_tiles(image, image_name, annotations, tile_size=256, overlap=64):
    """
    Create tiles from the image with corresponding annotations.
    Returns list of (tile_image, tile_annotations, tile_info) tuples.
    """
    tiles = []
    img_width, img_height = image.size

    step = tile_size - overlap
    tile_idx = 0

    for y in range(0, img_height - tile_size + 1, step):
        for x in range(0, img_width - tile_size + 1, step):
            # Extract tile
            tile = image.crop((x, y, x + tile_size, y + tile_size))

            # Find annotations that intersect with this tile
            tile_annotations = []
            for ann in annotations:
                # Check if annotation bbox intersects with tile
                ann_x1, ann_y1 = ann["x"], ann["y"]
                ann_x2, ann_y2 = ann_x1 + ann["width"], ann_y1 + ann["height"]

                tile_x1, tile_y1 = x, y
                tile_x2, tile_y2 = x + tile_size, y + tile_size

                # Check intersection
                if (ann_x1 < tile_x2 and ann_x2 > tile_x1 and
                    ann_y1 < tile_y2 and ann_y2 > tile_y1):

                    # Convert to tile-relative coordinates
                    rel_x = max(0, ann_x1 - x)
                    rel_y = max(0, ann_y1 - y)
                    rel_x2 = min(tile_size, ann_x2 - x)
                    rel_y2 = min(tile_size, ann_y2 - y)

                    tile_annotations.append({
                        "label": ann["label"],
                        "x": rel_x,
                        "y": rel_y,
                        "width": rel_x2 - rel_x,
                        "height": rel_y2 - rel_y,
                        "original_annotation": ann
                    })

            tile_info = {
                "source_image": image_name,
                "tile_index": tile_idx,
                "tile_x": x,
                "tile_y": y,
                "tile_size": tile_size
            }

            tiles.append((tile, tile_annotations, tile_info))
            tile_idx += 1

    return tiles


def create_label_studio_task(image_path, annotations, image_width, image_height):
    """Create a Label Studio task JSON for an image with annotations."""

    # Convert annotations to Label Studio format (percentage-based coordinates)
    results = []
    for i, ann in enumerate(annotations):
        # Label Studio uses percentage coordinates
        x_percent = (ann["x"] / image_width) * 100
        y_percent = (ann["y"] / image_height) * 100
        width_percent = (ann["width"] / image_width) * 100
        height_percent = (ann["height"] / image_height) * 100

        result_id = str(uuid.uuid4())[:8]

        results.append({
            "id": result_id,
            "type": "rectanglelabels",
            "from_name": "label",
            "to_name": "image",
            "original_width": image_width,
            "original_height": image_height,
            "image_rotation": 0,
            "value": {
                "rotation": 0,
                "x": x_percent,
                "y": y_percent,
                "width": width_percent,
                "height": height_percent,
                "rectanglelabels": [ann["label"]]
            }
        })

    task = {
        "data": {
            "image": str(image_path)
        },
        "predictions": [{
            "result": results,
            "score": 1.0
        }] if results else []
    }

    return task


def main():
    print("Loading symbols...")
    symbols = load_symbols()
    print(f"Loaded {len(symbols)} symbols: {list(symbols.keys())}")

    print(f"\nLoading floorplan from {FLOORPLAN_PATH}...")
    floorplan = Image.open(FLOORPLAN_PATH)
    print(f"Floorplan size: {floorplan.size}")

    all_floorplan_tasks = []
    all_tile_tasks = []
    all_annotations = {}

    print(f"\nGenerating {NUM_FLOORPLANS} floorplan versions...")

    for i in range(NUM_FLOORPLANS):
        print(f"\n--- Floorplan {i+1}/{NUM_FLOORPLANS} ---")

        # Generate floorplan with symbols
        result_image, annotations = place_symbols_on_floorplan(
            floorplan, symbols, SYMBOLS_PER_FLOORPLAN
        )

        # Save floorplan
        floorplan_name = f"floorplan_{i+1:02d}.png"
        floorplan_path = OUTPUT_DIR / "floorplans" / floorplan_name
        result_image.save(floorplan_path)
        print(f"Saved: {floorplan_path}")

        # Store annotations
        all_annotations[floorplan_name] = annotations

        # Create Label Studio task for full floorplan
        floorplan_task = create_label_studio_task(
            f"floorplans/{floorplan_name}",
            annotations,
            result_image.width,
            result_image.height
        )
        all_floorplan_tasks.append(floorplan_task)

        # Create tiles
        tiles = create_tiles(result_image, floorplan_name, annotations, TILE_SIZE, TILE_OVERLAP)
        print(f"Created {len(tiles)} tiles")

        tiles_with_symbols = 0
        for tile_img, tile_annotations, tile_info in tiles:
            tile_name = f"floorplan_{i+1:02d}_tile_{tile_info['tile_index']:03d}.png"
            tile_path = OUTPUT_DIR / "tiles" / tile_name
            tile_img.save(tile_path)

            if tile_annotations:
                tiles_with_symbols += 1

                # Create Label Studio task for tile
                tile_task = create_label_studio_task(
                    f"tiles/{tile_name}",
                    tile_annotations,
                    TILE_SIZE,
                    TILE_SIZE
                )
                all_tile_tasks.append(tile_task)

        print(f"Tiles with symbols: {tiles_with_symbols}")

    # Save Label Studio import files
    print("\nSaving Label Studio import files...")

    # Full floorplans
    floorplans_ls_path = OUTPUT_DIR / "label_studio" / "floorplans_import.json"
    with open(floorplans_ls_path, "w") as f:
        json.dump(all_floorplan_tasks, f, indent=2)
    print(f"Saved: {floorplans_ls_path}")

    # Tiles (only those with annotations)
    tiles_ls_path = OUTPUT_DIR / "label_studio" / "tiles_import.json"
    with open(tiles_ls_path, "w") as f:
        json.dump(all_tile_tasks, f, indent=2)
    print(f"Saved: {tiles_ls_path}")

    # Save raw annotations for reference
    annotations_path = OUTPUT_DIR / "label_studio" / "annotations_raw.json"
    with open(annotations_path, "w") as f:
        json.dump(all_annotations, f, indent=2)
    print(f"Saved: {annotations_path}")

    # Create Label Studio project config
    labels = list(symbols.keys())
    label_config = f"""<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    {chr(10).join(f'    <Label value="{label}" background="#{random.randint(0, 0xFFFFFF):06x}"/>' for label in labels)}
  </RectangleLabels>
</View>"""

    config_path = OUTPUT_DIR / "label_studio" / "labeling_config.xml"
    with open(config_path, "w") as f:
        f.write(label_config)
    print(f"Saved: {config_path}")

    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Generated floorplans: {NUM_FLOORPLANS}")
    print(f"Symbols per floorplan: {SYMBOLS_PER_FLOORPLAN}")
    print(f"Total tiles created: {NUM_FLOORPLANS * len(tiles)}")
    print(f"Tiles with annotations: {len(all_tile_tasks)}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nLabel Studio files:")
    print(f"  - {floorplans_ls_path.name}: Import for full floorplans")
    print(f"  - {tiles_ls_path.name}: Import for tiles with symbols")
    print(f"  - {config_path.name}: Labeling interface configuration")
    print("\nTo use in Label Studio:")
    print("  1. Create a new project")
    print("  2. Go to Settings > Labeling Interface")
    print("  3. Paste the contents of labeling_config.xml")
    print("  4. Import the JSON files via 'Import' button")


if __name__ == "__main__":
    main()
