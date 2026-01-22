# Blueprint Detection Service

YOLOv8-based detection service for electrical wiring components in blueprints.

## Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run the service
uvicorn app.main:app --port 5001
```

The service will be available at `http://localhost:5001`.

## Docker Setup

```bash
# Build the image
docker build -t detection-service .

# Run the container
docker run -p 5001:5001 detection-service
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check and model status |
| POST | `/api/detection/analyze` | Analyze image for electrical components |

## Supported File Types

- PNG, JPG, TIFF, BMP
- PDF (first page converted to image)

## Configuration

Environment variables (optional):

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `yolov8n.pt` | YOLO model file in `models/` |
| `CONFIDENCE_THRESHOLD` | `0.25` | Minimum detection confidence |

---

# Model Training Pipeline

This section documents how the YOLO model was trained for blueprint symbol detection.

## Overview

The model detects 37 different symbol classes commonly found in Swedish architectural blueprints, including electrical outlets, appliances, sensors, and controls.

## Training Pipeline Steps

### Step 1: Image Tiling

Large blueprint images are divided into smaller tiles for more effective detection of small symbols.

**Script:** `training/tile_image.py`

```python
from tile_image import tile_image

tile_image(
    image_path="blueprint.png",
    output_dir="tiles/",
    cols=6,
    rows=8,
    overlap=100  # 100px overlap between tiles
)
```

**Configuration:**
- Grid: 6 columns × 8 rows = 48 tiles per blueprint
- Overlap: 100px between adjacent tiles
- Output: `tile_r{row}_c{col}.png`

**Why tiling with overlap?**
- Blueprint symbols are small relative to the full image
- YOLO performs better on appropriately-sized objects
- 100px overlap ensures symbols at tile boundaries are fully captured in at least one tile

### Step 2: Manual Labeling

Tiles were labeled using Label Studio in YOLO format:
- Each label file (`.txt`) contains one line per detected object
- Format: `class_id x_center y_center width height` (normalized 0-1)

**Export structure:**
```
labeled_data/
├── images/          # 48 tile images (.png)
├── labels/          # 48 label files (.txt)
└── classes.txt      # 37 class names
```

### Step 3: Synthetic Data Augmentation

To increase the training dataset size from 48 to 459 images, augmentations were applied.

**Script:** `training/augment_data.py`

```python
from augment_data import augment_dataset

augment_dataset(
    source_images="labeled_data/images",
    source_labels="labeled_data/labels",
    output_dir="augmented_data",
    augmentations_per_image=10
)
```

**Augmentation techniques applied:**

| Category | Transforms | Purpose |
|----------|------------|---------|
| Geometric | Horizontal/vertical flip, rotation (±15°), affine (scale, translate, shear) | Orientation invariance |
| Color/Intensity | Brightness/contrast, CLAHE, gamma correction | Lighting invariance |
| Noise/Blur | Gaussian noise, Gaussian blur, motion blur | Scan quality variations |
| Artifacts | JPEG compression, posterization | Paper/scan artifacts |

**Result:** 48 → 459 images (~10x increase)

### Step 4: Train/Validation Split

**Script:** `training/prepare_dataset.py`

```python
# 85/15 split
# Training: 391 images
# Validation: 68 images
```

**Final dataset structure:**
```
dataset_augmented/
├── data.yaml        # YOLO configuration
├── train/
│   ├── images/      # 391 images
│   └── labels/      # 391 label files
└── val/
    ├── images/      # 68 images
    └── labels/      # 68 label files
```

### Step 5: Model Training

**Script:** `training/train.py`

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # Start from pretrained weights

model.train(
    data="dataset_augmented/data.yaml",
    epochs=150,
    imgsz=640,
    batch=16,
    patience=30,      # Early stopping
    mosaic=0.5,       # Reduced for small objects
    mixup=0.1,
    copy_paste=0.1,
)
```

**Output:**
```
runs/detect/blueprint_symbols_v2/
├── weights/
│   ├── best.pt      # Best model (use this)
│   └── last.pt      # Final epoch
├── results.png      # Training curves
└── confusion_matrix.png
```

## Training Metrics Explained

| Metric | Description |
|--------|-------------|
| **box_loss** | Bounding box localization accuracy ("where is it?") |
| **cls_loss** | Classification accuracy ("what symbol is it?") |
| **dfl_loss** | Distribution focal loss for precise boundaries |
| **mAP50** | Mean Average Precision @ 50% IoU (primary metric, 0-1) |

## Symbol Classes (37 total)

| ID | Code | Description |
|----|------|-------------|
| 0 | 1-VÄGSUTTAG | Single outlet |
| 1 | 2-VÄGSUTTAG | Double outlet |
| 2 | 2-VÄGSUTTAG INFÄLLT | Recessed double outlet |
| 3 | 3N/16A CEE-UTTAG | CEE outlet |
| 4 | 4-VÄGSUTTAG | Quad outlet |
| 5 | B BÄNKUTTAG | Bench outlet |
| 6 | BK BASKETKORG | Basketball hoop |
| 7 | BL SENSORBLANDARE | Sensor mixer |
| 8 | DA DÖRRAUTOMATIK | Door automation |
| 9 | DM DISKMASKIN | Dishwasher |
| 10 | F FUKTGIVARE | Humidity sensor |
| 11 | F SPISFLÄKT | Range hood |
| 12 | G1 GOLVBOX | Floor box |
| 13 | H HÖGTALARE | Speaker |
| 14 | HL HANDLAMPA | Hand lamp |
| 15 | HT HÅRTORK | Hair dryer |
| 16 | JA JALUSI | Blinds |
| 17 | K KOPPLINGSDOSA | Junction box |
| 18 | K KYL | Refrigerator |
| 19 | KM KAFFEMASKIN | Coffee machine |
| 20 | M MIKRO | Microwave |
| 21 | MN1 MANÖVERNISCH | Control niche |
| 22 | NBD NÖDBRYTDON | Emergency stop |
| 23 | OZ OZONGENERATOR | Ozone generator |
| 24 | P SMARTLOCK | Smart lock (P) |
| 25 | PX PERILEX SPIS | Perilex stove |
| 26 | RV RIDÅVÄRMARE | Curtain heater |
| 27 | S SMARTLOCK | Smart lock (S) |
| 28 | S STÄD | Cleaning |
| 29 | SK SKOTTKLOCKA | Shot clock |
| 30 | SRV STYRBOX | Control box |
| 31 | SU SERVICEUTTAG | Service outlet |
| 32 | T TEMPGIVARE | Temperature sensor |
| 33 | T TIMERUTTAG | Timer outlet |
| 34 | TM TVÄTTMASKIN | Washing machine |
| 35 | TT TORKTUMLARE | Tumble dryer |
| 36 | VU 2-VÄGSUTTAG | VU double outlet |

## Improving the Model

1. **More labeled data** - Label additional blueprints, especially for rare classes
2. **More augmentation** - Increase `augmentations_per_image` in augment script
3. **Larger model** - Try `yolov8s.pt` or `yolov8m.pt` instead of nano
4. **Tune confidence** - Lower threshold = more detections (but more false positives)

## Training Requirements

```bash
pip install ultralytics pillow albumentations opencv-python
```


## Label studio settings template

```
<View>
    <Image name="image" value="$image"/>
    <RectangleLabels name="label" toName="image">
      <!-- Vägsuttag -->
      <Label value="2-VÄGSUTTAG INFÄLLT" background="#8B0000"/>
      <Label value="2-VÄGSUTTAG" background="#FF0000"/>
      <Label value="1-VÄGSUTTAG" background="#FF4500"/>
      <Label value="4-VÄGSUTTAG" background="#FF6347"/>
      <Label value="VU 2-VÄGSUTTAG" background="#FF7F50"/>
      <Label value="H HÖGTALARE" background="#FFA500"/>
      <Label value="BL SENSORBLANDARE" background="#FFD700"/>
      <Label value="S STÄD" background="#FFFF00"/>
      <Label value="K KYL" background="#9ACD32"/>
      <Label value="T TIMERUTTAG" background="#32CD32"/>
      <Label value="B BÄNKUTTAG" background="#00FA9A"/>
      <Label value="M MIKRO" background="#00CED1"/>
      <Label value="F SPISFLÄKT" background="#1E90FF"/>
      <Label value="KM KAFFEMASKIN" background="#0000FF"/>
      <Label value="DM DISKMASKIN" background="#8A2BE2"/>
      <Label value="SU SERVICEUTTAG" background="#9932CC"/>
      <Label value="HL HANDLAMPA" background="#FF00FF"/>
      <Label value="HT HÅRTORK" background="#FF1493"/>
      <Label value="OZ OZONGENERATOR" background="#C71585"/>
      <Label value="PX PERILEX SPIS" background="#DB7093"/>
      <Label value="3N/16A CEE-UTTAG" background="#CD853F"/>
      <!-- Brytare -->
      <Label value="DA DÖRRAUTOMATIK" background="#556B2F"/>
      <Label value="BK BASKETKORG" background="#6B8E23"/>
      <Label value="SK SKOTTKLOCKA" background="#808000"/>
      <Label value="TT TORKTUMLARE" background="#008080"/>
      <Label value="TM TVÄTTMASKIN" background="#20B2AA"/>
      <Label value="JA JALUSI" background="#5F9EA0"/>
      <Label value="RV RIDÅVÄRMARE" background="#4682B4"/>
      <!-- Special -->
      <Label value="G1 GOLVBOX" background="#6A5ACD"/>
      <Label value="MN1 MANÖVERNISCH" background="#7B68EE"/>
      <Label value="NBD NÖDBRYTDON" background="#9370DB"/>
      <Label value="SRV STYRBOX" background="#BA55D3"/>
      <Label value="S SMARTLOCK" background="#DDA0DD"/>
      <Label value="P SMARTLOCK" background="#EE82EE"/>
      <Label value="F FUKTGIVARE" background="#DA70D6"/>
      <Label value="T TEMPGIVARE" background="#D8BFD8"/>
      <!-- Kopplingspunkter -->
      <Label value="K KOPPLINGSDOSA" background="#A9A9A9"/>
    </RectangleLabels>
  </View>
```

## Symbol naming

2-VÄGSUTTAG INFÄLLT
2-VÄGSUTTAG
1-VÄGSUTTAG
4-VÄGSUTTAG
VU 2-VÄGSUTTAG
H HÖGTALARE
BL SENSORBLANDARE
S STÄD
K KYL
T TIMERUTTAG
B BÄNKUTTAG
M MIKRO
F SPISFLÄKT
KM KAFFEMASKIN
DM DISKMASKIN
SU SERVICEUTTAG
HL HANDLAMPA
HT HÅRTORK
OZ OZONGENERATOR
PX PERILEX SPIS
3N/16A CEE-UTTAG

2-POL-BRYTARE
3-POL-BRYTARE

G1 GOLVBOX
MN1 MANÖVERNISCH
NBD NÖDBRYTDON
SRV STYRBOX
S SMARTLOCK
P SMARTLOCK
F FUKTGIVARE
T TEMPGIVARE