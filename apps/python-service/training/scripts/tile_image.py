#!/usr/bin/env python3
"""
Tile a large blueprint image into smaller chunks for annotation and training.

Usage:
    python tile_image.py input_image.png --output-dir tiles/ --tile-size 640 --overlap 64
"""

import argparse
from pathlib import Path

from PIL import Image


def tile_image(
    image_path: str,
    output_dir: str,
    tile_size: int = 640,
    overlap: int = 64,
) -> list[Path]:
    """
    Split a large image into overlapping tiles.

    Args:
        image_path: Path to the input image
        output_dir: Directory to save tiles
        tile_size: Size of each tile (square)
        overlap: Overlap between adjacent tiles to avoid cutting symbols

    Returns:
        List of paths to created tile images
    """
    img = Image.open(image_path)
    width, height = img.size

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    base_name = Path(image_path).stem
    stride = tile_size - overlap

    tiles_created = []
    tile_idx = 0

    y = 0
    row = 0
    while y < height:
        x = 0
        col = 0
        while x < width:
            # Calculate tile boundaries
            x1 = x
            y1 = y
            x2 = min(x + tile_size, width)
            y2 = min(y + tile_size, height)

            # Crop the tile
            tile = img.crop((x1, y1, x2, y2))

            # If tile is smaller than tile_size, pad it
            if tile.size[0] < tile_size or tile.size[1] < tile_size:
                padded = Image.new(img.mode, (tile_size, tile_size), (255, 255, 255))
                padded.paste(tile, (0, 0))
                tile = padded

            # Save tile with position info in filename
            tile_name = f"{base_name}_r{row:03d}_c{col:03d}.png"
            tile_path = output_path / tile_name
            tile.save(tile_path)
            tiles_created.append(tile_path)

            print(f"Created tile {tile_idx}: {tile_name} (x={x1}, y={y1})")

            tile_idx += 1
            col += 1
            x += stride

        row += 1
        y += stride

    # Save metadata for later reconstruction
    metadata_path = output_path / f"{base_name}_metadata.txt"
    with open(metadata_path, "w") as f:
        f.write(f"source_image: {image_path}\n")
        f.write(f"source_size: {width}x{height}\n")
        f.write(f"tile_size: {tile_size}\n")
        f.write(f"overlap: {overlap}\n")
        f.write(f"stride: {stride}\n")
        f.write(f"total_tiles: {tile_idx}\n")

    print(f"\nCreated {tile_idx} tiles in {output_dir}")
    print(f"Metadata saved to {metadata_path}")

    return tiles_created


def main():
    parser = argparse.ArgumentParser(description="Tile a large image for YOLO training")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--output-dir", "-o", default="tiles", help="Output directory")
    parser.add_argument("--tile-size", "-s", type=int, default=640, help="Tile size (default: 640)")
    parser.add_argument("--overlap", "-p", type=int, default=64, help="Overlap between tiles (default: 64)")

    args = parser.parse_args()

    tile_image(args.image, args.output_dir, args.tile_size, args.overlap)


if __name__ == "__main__":
    main()
