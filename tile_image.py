#!/usr/bin/env python3
"""Tile a large image into a grid of smaller images for YOLO training."""

from PIL import Image
from pathlib import Path


def tile_image(image_path: str, output_dir: str, cols: int = 6, rows: int = 8, overlap: int = 100):
    """
    Divide an image into a grid of tiles with overlap.

    Args:
        image_path: Path to the source image
        output_dir: Directory to save tile images
        cols: Number of columns in the grid
        rows: Number of rows in the grid
        overlap: Overlap in pixels between adjacent tiles
    """
    img = Image.open(image_path)
    width, height = img.size

    # Calculate tile size with overlap
    # tile_width * cols - overlap * (cols - 1) = width
    # tile_width = (width + overlap * (cols - 1)) / cols
    tile_width = (width + overlap * (cols - 1)) // cols
    tile_height = (height + overlap * (rows - 1)) // rows

    # Step size (distance between tile origins)
    step_x = tile_width - overlap
    step_y = tile_height - overlap

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Image size: {width}x{height}")
    print(f"Tile size: {tile_width}x{tile_height}")
    print(f"Overlap: {overlap}px")
    print(f"Step size: {step_x}x{step_y}")
    print(f"Creating {cols * rows} tiles...")

    for row in range(rows):
        for col in range(cols):
            left = col * step_x
            upper = row * step_y
            right = left + tile_width
            lower = upper + tile_height

            # Clamp to image boundaries
            right = min(right, width)
            lower = min(lower, height)

            tile = img.crop((left, upper, right, lower))

            tile_filename = f"tile_r{row:02d}_c{col:02d}.png"
            tile.save(output_path / tile_filename, "PNG")
            print(f"  Saved {tile_filename} ({left},{upper}) -> ({right},{lower})")

    print(f"\nDone! {cols * rows} tiles saved to {output_dir}")


if __name__ == "__main__":
    tile_image(
        image_path="/Users/solders/Documents/screenshots/blueprint.png",
        output_dir="/Users/solders/Documents/development/lab/probable-umbrella/tiles",
        cols=6,
        rows=8
    )
