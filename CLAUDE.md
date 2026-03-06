# CLAUDE.md

## Project Overview

**probable-umbrella** is a monorepo for detecting electrical components in Swedish-standard floorplan blueprints. It uses a custom-trained YOLOv8 model for object detection with a Tesseract OCR pipeline for attribute extraction.

## Architecture

- **apps/frontend/** — Next.js (App Router) + Tailwind CSS. Uses bun as package manager.
- **apps/python-service/** — FastAPI service wrapping the YOLOv8 detector + OCR pipeline. Runs on port 5001.
- **apps/python-service/training/** — Training data, Label Studio exports, augmentation scripts, and YOLO training scripts.
- **runs/** — YOLO training run outputs (weights, metrics).

## Running the Project

```bash
# Frontend
cd apps/frontend && bun install && bun run dev

# Python service (Docker)
docker-compose up python-service

# Python service (local)
cd apps/python-service && uvicorn app.main:app --reload --port 5001
```

## Key Conventions

- Python: FastAPI with Pydantic v2 models, async endpoints, type hints required.
- Frontend: React components follow single-responsibility. See `apps/frontend/CLAUDE.md`.
- Training: Always use GPU acceleration (MPS on Apple Silicon). See `apps/python-service/training/CLAUDE.md`.
- Swedish electrical standard for symbol naming and classification.

## Tech Stack

| Layer | Tech |
|-------|------|
| ML/Detection | YOLOv8 (ultralytics), PyTorch, OpenCV |
| OCR | Tesseract (pytesseract), PIL |
| Backend API | FastAPI, uvicorn, Pydantic |
| Frontend | Next.js 15, React, TypeScript, Tailwind CSS |
| Package mgmt | bun (frontend), pip (python) |
| Infra | Docker Compose |

## Python Service Structure

```
app/
  main.py          — FastAPI app + lifespan (model loading)
  config.py        — Pydantic settings
  core/
    detector.py    — YOLO inference wrapper
    ocr_pipeline.py — OCR orchestration
    ocr/           — OCR submodules (preprocessor, text_detector, roi_extractor, etc.)
  api/routes/      — FastAPI route handlers
  models/schemas.py — Pydantic request/response models
```

## Training Scripts (apps/python-service/training/scripts/)

- `train.py` — YOLO training entry point
- `augment_data.py` — Data augmentation
- `cleanup_yolo_export.py` — Clean Label Studio YOLO exports
- `tile_image.py` — Tile large floorplan images
- `prepare_dataset.py` — Dataset preparation
- `export_to_labelstudio.py` / `setup_labelstudio.py` — Label Studio integration
