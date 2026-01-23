#!/usr/bin/env python3
"""
Tile a large blueprint image into smaller chunks for annotation and training.

Usage:
    # Grid-based tiling (recommended):
    python tile_image.py input_image.png --output-dir tiles/ --cols 5 --rows 5 --overlap 100

    # Fixed tile size:
    python tile_image.py input_image.png --output-dir tiles/ --tile-size 640 --overlap 64
"""

import argparse
from pathlib import Path

from PIL import Image


def tile_image_grid(
    image_path: str,
    output_dir: str,
    cols: int = 5,
    rows: int = 5,
    overlap: int = 100,
) -> list[Path]:
    """
    Split a large image into a grid of overlapping tiles.

    Args:
        image_path: Path to the input image
        output_dir: Directory to save tiles
        cols: Number of columns in the grid
        rows: Number of rows in the grid
        overlap: Overlap in pixels between adjacent tiles

    Returns:
        List of paths to created tile images
    """
    img = Image.open(image_path)
    width, height = img.size

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    base_name = Path(image_path).stem

    # Calculate tile dimensions based on grid
    # Formula: tile_size = (image_size + (n-1) * overlap) / n
    tile_width = (width + (cols - 1) * overlap) // cols
    tile_height = (height + (rows - 1) * overlap) // rows

    # Calculate stride (step between tile origins)
    stride_x = tile_width - overlap
    stride_y = tile_height - overlap

    print(f"Image size: {width}x{height}")
    print(f"Grid: {cols}x{rows} = {cols * rows} tiles")
    print(f"Tile size: {tile_width}x{tile_height}")
    print(f"Overlap: {overlap}px")
    print(f"Stride: {stride_x}x{stride_y}")
    print()

    tiles_created = []
    tile_idx = 0

    for row in range(rows):
        for col in range(cols):
            x1 = col * stride_x
            y1 = row * stride_y
            x2 = x1 + tile_width
            y2 = y1 + tile_height

            # Clamp to image boundaries
            x2 = min(x2, width)
            y2 = min(y2, height)

            tile = img.crop((x1, y1, x2, y2))

            # Pad if necessary (edge tiles)
            if tile.size[0] < tile_width or tile.size[1] < tile_height:
                padded = Image.new(img.mode, (tile_width, tile_height), (255, 255, 255))
                padded.paste(tile, (0, 0))
                tile = padded

            tile_name = f"{base_name}_r{row:02d}_c{col:02d}.png"
            tile_path = output_path / tile_name
            tile.save(tile_path)
            tiles_created.append(tile_path)

            print(f"  {tile_name} ({x1},{y1}) -> ({x2},{y2})")
            tile_idx += 1

    # Save metadata
    metadata_path = output_path / f"{base_name}_metadata.txt"
    with open(metadata_path, "w") as f:
        f.write(f"source_image: {image_path}\n")
        f.write(f"source_size: {width}x{height}\n")
        f.write(f"grid: {cols}x{rows}\n")
        f.write(f"tile_size: {tile_width}x{tile_height}\n")
        f.write(f"overlap: {overlap}\n")
        f.write(f"stride: {stride_x}x{stride_y}\n")
        f.write(f"total_tiles: {tile_idx}\n")

    print(f"\nCreated {tile_idx} tiles in {output_dir}")
    print(f"Metadata saved to {metadata_path}")

    return tiles_created


def main():
    parser = argparse.ArgumentParser(description="Tile a large image for YOLO training")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--output-dir", "-o", default="tiles", help="Output directory")
    parser.add_argument("--cols", "-c", type=int, default=5, help="Number of columns (default: 5)")
    parser.add_argument("--rows", "-r", type=int, default=5, help="Number of rows (default: 5)")
    parser.add_argument("--overlap", "-p", type=int, default=100, help="Overlap between tiles in pixels (default: 100)")

    args = parser.parse_args()

    tile_image_grid(args.image, args.output_dir, args.cols, args.rows, args.overlap)


if __name__ == "__main__":
    main()
