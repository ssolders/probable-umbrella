import asyncio
import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.config import settings
from app.models.schemas import (
    BoundingBox,
    ComponentAttributes,
    Detection,
    DetectionResponse,
)

logger = logging.getLogger(__name__)

# Lazy import for OCR pipeline to avoid slow startup
_ocr_pipeline = None


def _get_ocr_pipeline():
    """Get or initialize the OCR pipeline (lazy loading)."""
    global _ocr_pipeline
    if _ocr_pipeline is None:
        from app.core.ocr_pipeline import get_ocr_pipeline
        _ocr_pipeline = get_ocr_pipeline()
    return _ocr_pipeline


def _resolve_models_path() -> Path:
    """Resolve models directory path, handling both absolute and relative paths."""
    models_dir = Path(settings.models_dir)
    if models_dir.is_absolute():
        return models_dir
    # Relative path: resolve from service directory
    this_dir = Path(__file__).parent.resolve()
    service_dir = this_dir.parent.parent
    return (service_dir / models_dir).resolve()


_MODELS_PATH = _resolve_models_path()


class Detector:
    def __init__(self):
        self.model: YOLO | None = None
        self.model_version: str = settings.model_name

    def load_model(self) -> None:
        model_path = _MODELS_PATH / settings.model_name
        logger.info("Looking for model at: %s", model_path)
        if model_path.exists():
            logger.info("Loading custom model: %s", model_path)
            self.model = YOLO(str(model_path))
            self.model_version = settings.model_name
        else:
            logger.warning("Model not found at %s, falling back to %s", model_path, settings.model_name)
            self.model = YOLO(settings.model_name)
            self.model_version = settings.model_name

    def is_loaded(self) -> bool:
        return self.model is not None

    def _detect_sync(
        self, image: Image.Image, classify_attrs: bool = False
    ) -> tuple[list[Detection], float]:
        if self.model is None:
            raise RuntimeError("Model not loaded")

        start_time = time.perf_counter()

        img_array = np.array(image)

        results = self.model(
            img_array,
            conf=settings.confidence_threshold,
            verbose=False
        )

        processing_time = (time.perf_counter() - start_time) * 1000

        detections: list[Detection] = []

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None:
                img_height, img_width = img_array.shape[:2]

                for i in range(len(boxes)):
                    box = boxes[i]
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    label = result.names[class_id]

                    x_norm = x1 / img_width
                    y_norm = y1 / img_height
                    width_norm = (x2 - x1) / img_width
                    height_norm = (y2 - y1) / img_height

                    detections.append(Detection(
                        label=label,
                        confidence=round(confidence, 4),
                        bounding_box=BoundingBox(
                            x=round(x_norm, 4),
                            y=round(y_norm, 4),
                            width=round(width_norm, 4),
                            height=round(height_norm, 4)
                        ),
                        class_id=class_id,
                        attributes=None,
                    ))

        # Suppress overlapping cross-class detections (e.g. outlet ghost
        # on top of a switch). Keep the higher-confidence detection.
        detections = self._cross_class_nms(detections, iou_threshold=0.3)

        # Run OCR pipeline for attribute extraction if enabled
        if classify_attrs and detections:
            try:
                ocr_pipeline = _get_ocr_pipeline()
                detections = ocr_pipeline.process(image, detections)
            except Exception as e:
                logger.warning("OCR pipeline failed, continuing without attributes: %s", str(e)[:200])

        return detections, processing_time

    @staticmethod
    def _cross_class_nms(
        detections: list[Detection], iou_threshold: float = 0.3
    ) -> list[Detection]:
        """Remove lower-confidence detection when two different classes overlap.

        Standard YOLO NMS only suppresses within the same class. This handles
        cases like a switch location also triggering a false outlet detection.
        """
        if len(detections) <= 1:
            return detections

        def iou(a: BoundingBox, b: BoundingBox) -> float:
            x1 = max(a.x, b.x)
            y1 = max(a.y, b.y)
            x2 = min(a.x + a.width, b.x + b.width)
            y2 = min(a.y + a.height, b.y + b.height)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area_a = a.width * a.height
            area_b = b.width * b.height
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0

        # Sort by confidence descending
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        keep: list[Detection] = []

        for det in sorted_dets:
            suppressed = False
            for kept in keep:
                if det.class_id != kept.class_id:
                    if iou(det.bounding_box, kept.bounding_box) > iou_threshold:
                        suppressed = True
                        break
            if not suppressed:
                keep.append(det)

        if len(keep) < len(detections):
            logger.info(
                "Cross-class NMS removed %d overlapping detections",
                len(detections) - len(keep),
            )

        return keep

    async def detect(
        self, image_bytes: bytes, classify_attributes: bool | None = None
    ) -> DetectionResponse:
        image = Image.open(__import__("io").BytesIO(image_bytes))

        if image.mode != "RGB":
            image = image.convert("RGB")

        width, height = image.size

        # Use config default if not specified
        classify_attrs = (
            classify_attributes
            if classify_attributes is not None
            else settings.classify_attributes
        )

        loop = asyncio.get_event_loop()
        detections, processing_time = await loop.run_in_executor(
            None, self._detect_sync, image, classify_attrs
        )

        return DetectionResponse(
            success=True,
            image_width=width,
            image_height=height,
            detections=detections,
            processing_time_ms=round(processing_time, 2),
            model_version=self.model_version
        )


detector = Detector()
