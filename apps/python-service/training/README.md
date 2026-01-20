# Blueprint Symbol Detection Training

Train a YOLOv8 model to detect Swedish electrical symbols in blueprints.

## Quick Start

### 1. Set up environment

```bash
cd apps/python-service/training
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install ultralytics pillow label-studio
```

### 2. Prepare reference materials

```bash
python scripts/extract_legend_symbols.py \
    reference/legend_1.png \
    reference/legend_2.png \
    reference/legend_3.png \
    --output-dir reference/
```

This creates `reference/class_reference.txt` with all 37 symbol classes mapped.

### 3. Annotate your images

**Option A: Label Studio (Recommended)**

```bash
label-studio start
```

1. Create a new project
2. Import images from `reference/partial_blueprint.png`
3. Set up labeling config for object detection (bounding boxes)
4. Import class names from `dataset/data.yaml`
5. Draw bounding boxes around each symbol
6. Export as "YOLO" format to `dataset/`

**Option B: Roboflow (Cloud)**

1. Go to https://roboflow.com
2. Create free account
3. Upload images
4. Annotate with bounding boxes
5. Export as "YOLOv8" format

### 4. Tile large blueprints (when ready)

```bash
python scripts/tile_image.py \
    /path/to/large_blueprint.png \
    --output-dir dataset/images/train/ \
    --tile-size 640 \
    --overlap 64
```

### 5. Split data

Move ~20% of annotated images to validation:

```bash
# After annotating, move some to val/
mv dataset/images/train/tile_00{1,5,9}* dataset/images/val/
mv dataset/labels/train/tile_00{1,5,9}* dataset/labels/val/
```

### 6. Train

```bash
python scripts/train.py \
    --data dataset/data.yaml \
    --epochs 100 \
    --model n \
    --batch 16
```

Training outputs saved to `runs/detect/blueprint-symbols/`

### 7. Use trained model

Copy the best weights to the service:

```bash
cp runs/detect/blueprint-symbols/weights/best.pt ../models/blueprint-symbols.pt
```

Update the service config:

```bash
# In .env or docker-compose.yml
MODEL_NAME=blueprint-symbols.pt
```

## Directory Structure

```
training/
├── dataset/
│   ├── data.yaml           # Class definitions
│   ├── images/
│   │   ├── train/          # Training images
│   │   └── val/            # Validation images
│   └── labels/
│       ├── train/          # YOLO format labels
│       └── val/
├── reference/
│   ├── partial_blueprint.png
│   ├── legend_1.png
│   ├── legend_2.png
│   ├── legend_3.png
│   └── class_reference.txt
├── scripts/
│   ├── tile_image.py       # Split large images
│   ├── train.py            # Training script
│   └── extract_legend_symbols.py
└── runs/                   # Training outputs (created during training)
```

## YOLO Label Format

Each `.txt` file in `labels/` contains one line per object:

```
class_id x_center y_center width height
```

All values are normalized (0-1) relative to image dimensions.

Example for a cleaning outlet (class 7) in the center of an image:
```
7 0.5 0.5 0.04 0.06
```

## Tips

1. **Start small**: Annotate the partial blueprint first (~20 symbols) to validate the workflow
2. **Be consistent**: Include the letter label (S, K, TT, etc.) in the bounding box
3. **Overlap tiles**: Use 64px overlap to avoid cutting symbols at tile edges
4. **Check class balance**: Ensure each class has at least 20-50 examples
5. **Validate early**: Run training with just 10 epochs first to catch issues

## Symbol Classes (37 total)

See `dataset/data.yaml` for full list. Main categories:

- **Outlets (0-20)**: Wall outlets with letter codes (S, K, B, M, etc.)
- **Switches (21-27)**: 2-pole and 3-pole switches (TT, TM, DA, etc.)
- **Special (28-36)**: Floor boxes, control units, sensors
