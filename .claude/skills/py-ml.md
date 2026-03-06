---
name: py-ml
description: "Use for Python ML/computer vision tasks: YOLOv8 training, data augmentation, dataset preparation, model evaluation, OCR pipeline work, and inference debugging.\n\nTRIGGER when: code involves ultralytics, YOLOv8, PyTorch, OpenCV, Tesseract/pytesseract, training scripts, dataset preparation, Label Studio, data augmentation, model metrics (mAP, precision, recall), or the user asks about training, detection, or OCR.\n\nDO NOT TRIGGER when: general Python/FastAPI work, frontend tasks, Docker config, or non-ML code."
---

# Python ML / Computer Vision Skill

You are working on a YOLOv8-based object detection system for electrical components in Swedish-standard floorplan blueprints, with a Tesseract OCR pipeline for attribute extraction.

## Project Layout

- `apps/python-service/` — FastAPI service with YOLO detector + OCR pipeline
- `apps/python-service/training/` — Training data, scripts, Label Studio exports
- `apps/python-service/training/scripts/` — All training/data scripts
- `runs/` — YOLO training outputs (weights at `runs/detect/*/weights/best.pt`)

## Training

- Always use GPU acceleration. On macOS Apple Silicon: `device='mps'`
- Training entry point: `apps/python-service/training/scripts/train.py`
- Run training in the background so the user isn't blocked
- Model weights go to `runs/detect/<run-name>/weights/`
- The docker-compose mounts `runs/detect/blueprint-symbols-v23/weights` as the model dir

### Key ultralytics patterns

```python
from ultralytics import YOLO

# Training
model = YOLO('yolov8n.pt')  # or path to existing best.pt for transfer learning
model.train(
    data='path/to/data.yaml',
    epochs=100,
    imgsz=640,
    device='mps',  # Apple Silicon
    batch=16,
    name='blueprint-symbols-vXX',
)

# Evaluation
metrics = model.val()
# metrics.box.map    — mAP@0.5:0.95
# metrics.box.map50  — mAP@0.5
# metrics.box.mp     — mean precision
# metrics.box.mr     — mean recall

# Export
model.export(format='torchscript')
```

## Data Pipeline

1. **Raw images** → `training/images/`
2. **Labeling** → Label Studio (export as YOLO format)
3. **Cleanup** → `scripts/cleanup_yolo_export.py` (Label Studio exports all attributes as classes — this script fixes that)
4. **Tiling** → `scripts/tile_image.py` (large floorplans get tiled into smaller pieces)
5. **Augmentation** → `scripts/augment_data.py` → output in `training/augmented/`
6. **Dataset prep** → `scripts/prepare_dataset.py` → creates train/val splits with `data.yaml`

## OCR Pipeline

Located at `apps/python-service/app/core/ocr/`:
- `preprocessor.py` — Image preprocessing for OCR
- `text_detector.py` — Text region detection
- `roi_extractor.py` — Extract regions of interest around detections
- `text_associator.py` — Associate text with detected components
- `text_parser.py` — Parse extracted text into structured attributes
- `raw_code_classifier.py` — Classify raw text codes

Pipeline orchestrated by `app/core/ocr_pipeline.py`, lazily loaded in `detector.py`.

## Swedish Electrical Standard

Symbol names and classifications follow the Swedish electrical standard (SS 4364000). Be aware of Swedish terminology for component labels and attributes.

## Best Practices

- When modifying detection logic, test with real floorplan images
- Confidence threshold is configurable via `CONFIDENCE_THRESHOLD` env var (default 0.25)
- Bounding boxes are normalized (0-1 range) in API responses
- The OCR pipeline is optional, controlled by `CLASSIFY_ATTRIBUTES` config
- When adding new training scripts, follow existing patterns in `training/scripts/`
- Always check `training/CLAUDE.md` for training-specific guidelines
