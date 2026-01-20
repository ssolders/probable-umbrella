import asyncio
import time
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.config import settings
from app.models.schemas import BoundingBox, Detection, DetectionResponse


class Detector:
    def __init__(self):
        self.model: YOLO | None = None
        self.model_version: str = settings.model_name

    def load_model(self) -> None:
        model_path = Path(settings.models_dir) / settings.model_name
        if model_path.exists():
            self.model = YOLO(str(model_path))
        else:
            self.model = YOLO(settings.model_name)
        self.model_version = settings.model_name

    def is_loaded(self) -> bool:
        return self.model is not None

    def _detect_sync(self, image: Image.Image) -> tuple[list[Detection], float]:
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
                        class_id=class_id
                    ))

        return detections, processing_time

    async def detect(self, image_bytes: bytes) -> DetectionResponse:
        image = Image.open(__import__("io").BytesIO(image_bytes))

        if image.mode != "RGB":
            image = image.convert("RGB")

        width, height = image.size

        loop = asyncio.get_event_loop()
        detections, processing_time = await loop.run_in_executor(
            None, self._detect_sync, image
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
