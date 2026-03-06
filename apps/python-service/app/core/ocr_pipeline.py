"""Main OCR pipeline orchestrator for attribute extraction."""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from app.core.ocr.code_classifier import CodeClassifier, get_code_classifier
from app.core.ocr.preprocessor import OCRPreprocessor
from app.core.ocr.raw_code_classifier import RawCodeClassifier
from app.core.ocr.roi_extractor import DetectionInfo, ROIExtractor
from app.core.ocr.text_associator import (
    DetectionWithBox,
    ParsedTextWithLocation,
    TextAssociator,
)
from app.core.ocr.text_detector import TextDetector
from app.core.ocr.text_parser import TextParser
from app.models.schemas import BoundingBox, ComponentAttributes, Detection

logger = logging.getLogger(__name__)


class OCRPipeline:
    """Orchestrates the full OCR pipeline for attribute extraction."""

    def __init__(
        self,
        expansion_ratio: float = 0.5,
        max_distance_px: int = 150,
        min_ocr_confidence: float = 0.4,
    ):
        """
        Initialize OCR pipeline components.

        Args:
            expansion_ratio: ROI expansion ratio around detections
            max_distance_px: Maximum pixel distance for text association
            min_ocr_confidence: Minimum OCR confidence threshold
        """
        self.roi_extractor = ROIExtractor(
            expansion_ratio=expansion_ratio,
            max_distance_px=max_distance_px,
        )
        self.preprocessor = OCRPreprocessor()
        self.text_detector = TextDetector()
        self.raw_code_classifier = RawCodeClassifier()
        self.code_classifier = get_code_classifier()
        self.text_parser = TextParser()
        self.text_associator = TextAssociator(max_distance_px=max_distance_px)
        self.min_ocr_confidence = min_ocr_confidence

    def process(
        self,
        image: Image.Image,
        detections: list[Detection],
    ) -> list[Detection]:
        """
        Run full OCR pipeline to extract attributes for detections.

        Pipeline:
        1. Convert image to numpy array
        2. For each detection, extract expanded ROI
        3. Preprocess ROI for OCR
        4. Run PaddleOCR text detection
        5. Parse structured text and classify raw codes
        6. Associate text with detections
        7. Update detection attributes

        Args:
            image: PIL Image
            detections: List of Detection objects from YOLO

        Returns:
            Updated list of Detection objects with OCR-extracted attributes
        """
        if not detections:
            return detections

        # Convert to numpy array
        img_array = np.array(image)
        img_height, img_width = img_array.shape[:2]

        logger.info(
            "Processing %d detections for OCR (image: %dx%d)",
            len(detections),
            img_width,
            img_height,
        )

        # Step 1: Classify raw_code using CNN if model is available
        cnn_raw_codes: dict[int, tuple[str | None, float]] = {}
        if self.code_classifier.is_model_loaded:
            cnn_raw_codes = self._classify_codes_with_cnn(
                img_array, detections, img_width, img_height
            )
            for i, (code, conf) in cnn_raw_codes.items():
                if code:
                    logger.info(
                        "CNN classified detection %d: raw_code=%s (conf=%.2f)",
                        i, code, conf,
                    )

        # Step 2: Run OCR for numeric fields (height, current, phase, device_id)
        all_text_detections = self._detect_text_in_image(img_array)
        logger.info("Found %d total text regions", len(all_text_detections))

        # Filter to only text near detections
        all_text_detections = self._filter_text_near_detections(
            all_text_detections, detections, img_width, img_height
        )
        logger.info("Filtered to %d text regions near detections", len(all_text_detections))

        # Secondary pass: detect single chars around each detection
        # Skip if CNN classifier handled raw_code
        if not self.code_classifier.is_model_loaded:
            single_char_detections = self._detect_single_chars_around_detections(
                img_array, detections, img_width, img_height
            )
            if single_char_detections:
                logger.info("Found %d single char detections", len(single_char_detections))
            all_text_detections.extend(single_char_detections)

        # Parse all detected text
        parsed_texts = self._parse_text_detections(all_text_detections)

        # Create detection info for association
        detection_boxes = [
            DetectionWithBox(
                index=i,
                center_x=(det.bounding_box.x + det.bounding_box.width / 2) * img_width,
                center_y=(det.bounding_box.y + det.bounding_box.height / 2) * img_height,
                width=det.bounding_box.width * img_width,
                height=det.bounding_box.height * img_height,
            )
            for i, det in enumerate(detections)
        ]

        # Associate text with detections
        associations = self.text_associator.associate(detection_boxes, parsed_texts)
        merged = self.text_associator.merge_associations(associations)

        # Log associations for debugging
        for det_idx, parsed in merged.items():
            if parsed.raw_code or parsed.device_id or parsed.height_ofg_mm:
                logger.info("Detection %d OCR associated: raw_code=%s, device_id=%s, height=%s",
                           det_idx, parsed.raw_code, parsed.device_id, parsed.height_ofg_mm)

        # Update detection attributes — CNN raw_code takes priority over OCR
        updated_detections = []
        for i, det in enumerate(detections):
            parsed = merged.get(i)
            cnn_code, cnn_conf = cnn_raw_codes.get(i, (None, 0.0))

            if parsed:
                # If CNN provided raw_code, override OCR result
                if cnn_code:
                    parsed.raw_code = cnn_code
                attributes = self._create_attributes(det, parsed)
            elif cnn_code:
                # CNN found a code but OCR found nothing else
                from app.core.ocr.text_parser import ParsedText
                parsed = ParsedText(raw_text="", raw_code=cnn_code)
                attributes = self._create_attributes(det, parsed)
            else:
                attributes = det.attributes or ComponentAttributes()

            updated_detections.append(
                Detection(
                    label=det.label,
                    confidence=det.confidence,
                    bounding_box=det.bounding_box,
                    class_id=det.class_id,
                    attributes=attributes,
                )
            )

        return updated_detections

    def _classify_codes_with_cnn(
        self,
        img_array: np.ndarray,
        detections: list[Detection],
        img_width: int,
        img_height: int,
    ) -> dict[int, tuple[str | None, float]]:
        """Classify raw_code for each detection using the CNN model.

        Extracts an expanded crop (1.8x) around each detection and runs it
        through the MobileNetV3-Small classifier.
        """
        results: dict[int, tuple[str | None, float]] = {}
        expansion_factor = 1.8

        for i, det in enumerate(detections):
            x = int(det.bounding_box.x * img_width)
            y = int(det.bounding_box.y * img_height)
            w = int(det.bounding_box.width * img_width)
            h = int(det.bounding_box.height * img_height)

            # Expand crop around detection center
            cx, cy = x + w // 2, y + h // 2
            crop_size = int(max(w, h) * expansion_factor)
            half = crop_size // 2

            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x2 = min(img_width, cx + half)
            y2 = min(img_height, cy + half)

            crop = img_array[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            code, conf = self.code_classifier.classify_crop(crop)
            results[i] = (code, conf)

        return results

    def _detect_text_in_image(self, img_array: np.ndarray) -> list:
        """Detect all text in the image."""
        try:
            return self.text_detector.detect_text(
                img_array, min_confidence=self.min_ocr_confidence
            )
        except Exception as e:
            logger.warning("OCR detection failed (OCR disabled): %s", e)
            return []

    def _filter_text_near_detections(
        self,
        text_detections: list,
        detections: list[Detection],
        img_width: int,
        img_height: int,
    ) -> list:
        """Filter text detections to only those near symbol detections.

        Uses detection-size-relative distance: 3x the detection's larger
        dimension, capped at the pipeline's max_distance_px.
        """
        import math

        filtered = []

        for td in text_detections:
            text_cx, text_cy = td.center

            for det in detections:
                det_cx = (det.bounding_box.x + det.bounding_box.width / 2) * img_width
                det_cy = (det.bounding_box.y + det.bounding_box.height / 2) * img_height
                det_size = max(det.bounding_box.width * img_width,
                               det.bounding_box.height * img_height)
                effective_max = min(det_size * 3, self.text_associator.max_distance_px)

                distance = math.sqrt((text_cx - det_cx) ** 2 + (text_cy - det_cy) ** 2)

                if distance <= effective_max:
                    filtered.append(td)
                    break

        return filtered

    def _detect_single_chars_around_detections(
        self,
        img_array: np.ndarray,
        detections: list[Detection],
        img_width: int,
        img_height: int,
    ) -> list:
        """Run single character detection around each detection.

        This is a secondary pass to catch single letters (B, S, etc.)
        that the full-image OCR might miss.
        """
        from app.core.ocr.text_detector import TextDetection

        all_chars: list[TextDetection] = []
        seen_keys: set[str] = set()

        for det in detections:
            x = int(det.bounding_box.x * img_width)
            y = int(det.bounding_box.y * img_height)
            w = int(det.bounding_box.width * img_width)
            h = int(det.bounding_box.height * img_height)

            # Expand by 1.5x the detection size (tighter than old 100px fixed)
            det_size = max(w, h)
            expansion_px = int(det_size * 1.5)

            x1 = max(0, x - expansion_px)
            y1 = max(0, y - expansion_px)
            x2 = min(img_width, x + w + expansion_px)
            y2 = min(img_height, y + h + expansion_px)

            try:
                chars = self.text_detector.detect_single_chars_in_region(
                    img_array, x1, y1, x2 - x1, y2 - y1,
                    min_confidence=0.4
                )

                for char in chars:
                    key = f"{char.text}_{int(char.center[0]/10)}_{int(char.center[1]/10)}"
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    all_chars.append(char)

            except Exception as e:
                logger.debug("Single char detection failed: %s", e)
                continue

        return all_chars

    def _detect_text_around_detections_roi(
        self,
        img_array: np.ndarray,
        detections: list[Detection],
        img_width: int,
        img_height: int,
    ) -> list:
        """Detect text only in regions around each detection."""
        from app.core.ocr.text_detector import TextDetection

        all_texts: list[TextDetection] = []
        seen_texts: set[str] = set()  # Avoid duplicates

        # Expansion in pixels around each detection
        # Use larger expansion for small symbols
        expansion_px = 200

        for det in detections:
            # Convert normalized coords to pixels
            x = int(det.bounding_box.x * img_width)
            y = int(det.bounding_box.y * img_height)
            w = int(det.bounding_box.width * img_width)
            h = int(det.bounding_box.height * img_height)

            # Expand region
            x1 = max(0, x - expansion_px)
            y1 = max(0, y - expansion_px)
            x2 = min(img_width, x + w + expansion_px)
            y2 = min(img_height, y + h + expansion_px)

            # Extract ROI
            roi = img_array[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            try:
                # Run OCR on ROI
                roi_texts = self.text_detector.detect_text(
                    roi, min_confidence=self.min_ocr_confidence
                )

                if roi_texts:
                    logger.debug("ROI around detection found %d texts: %s",
                                len(roi_texts), [t.text for t in roi_texts])

                # Offset coordinates back to full image
                for td in roi_texts:
                    # Create unique key for deduplication
                    text_key = f"{td.text}_{int(td.center[0] + x1)}_{int(td.center[1] + y1)}"
                    if text_key in seen_texts:
                        continue
                    seen_texts.add(text_key)

                    # Offset bbox to image coordinates
                    offset_bbox = tuple(
                        (p[0] + x1, p[1] + y1) for p in td.bbox
                    )
                    all_texts.append(
                        TextDetection(
                            text=td.text,
                            bbox=offset_bbox,
                            confidence=td.confidence,
                        )
                    )
            except Exception as e:
                logger.debug("OCR failed for ROI: %s", e)
                continue

        return all_texts

    def is_available(self) -> bool:
        """Check if OCR is available and working."""
        try:
            self.text_detector._ensure_initialized()
            return True
        except Exception:
            return False

    def _parse_text_detections(
        self, text_detections: list
    ) -> list[ParsedTextWithLocation]:
        """Parse and classify all detected text.

        When the CNN model is loaded, OCR is only used for numeric fields
        (height, current, phase, device_id). raw_code classification is
        handled entirely by the CNN — OCR-derived raw_codes are stripped
        to prevent false positives from noisy blueprint text.
        """
        cnn_handles_raw_code = self.code_classifier.is_model_loaded
        parsed_texts: list[ParsedTextWithLocation] = []

        for text_det in text_detections:
            # Parse structured text
            parsed = self.text_parser.parse(text_det.text)

            if cnn_handles_raw_code:
                # CNN is the sole authority for raw_code — clear any
                # OCR-derived raw_code to avoid false positives
                parsed.raw_code = None
            else:
                # Fallback: use dictionary-based classification on OCR text
                if parsed.raw_code:
                    meaning, confidence = self.raw_code_classifier.classify(parsed.raw_code)
                    if meaning:
                        parsed.raw_code = self.raw_code_classifier._normalize(parsed.raw_code)
                    else:
                        parsed.raw_code = None
                else:
                    meaning, confidence = self.raw_code_classifier.classify(text_det.text)
                    if meaning and confidence >= 0.7:
                        parsed.raw_code = self.raw_code_classifier._normalize(text_det.text)

            parsed_texts.append(
                ParsedTextWithLocation(
                    parsed=parsed,
                    center_x=text_det.center[0],
                    center_y=text_det.center[1],
                    width=text_det.width,
                    height=text_det.height,
                    confidence=text_det.confidence,
                )
            )

        return parsed_texts

    def _create_attributes(
        self, detection: Detection, parsed: "ParsedText"
    ) -> ComponentAttributes:
        """Create ComponentAttributes from parsed OCR text."""
        # Start with existing attributes if available
        existing = detection.attributes or ComponentAttributes()

        # Get raw code meaning
        raw_code_meaning = None
        if parsed.raw_code:
            raw_code_meaning = self.code_classifier.get_code_meaning(parsed.raw_code)

        # Map raw code meaning to function if not already set
        function = existing.function
        if function == "unknown" and raw_code_meaning:
            function = raw_code_meaning

        # Map phase string to phase_type
        phase_type = existing.phase_type
        if phase_type == "unknown" and parsed.phase_string:
            if parsed.phase_string == "3~":
                phase_type = "three_phase"
            elif parsed.phase_string == "1~":
                phase_type = "single_phase"

        # Map current to current_rating
        current_rating = existing.current_rating
        if current_rating == "unknown" and parsed.current_a:
            current_rating = f"{parsed.current_a}A"

        return ComponentAttributes(
            function=function,
            installation_type=existing.installation_type,
            grounding_type=existing.grounding_type,
            outlet_count=existing.outlet_count,
            current_rating=current_rating,
            phase_type=phase_type,
            polarity=existing.polarity,
            control_type=existing.control_type,
            raw_code=parsed.raw_code,
            raw_code_meaning=raw_code_meaning,
            device_id=parsed.device_id,
            height_ofg_mm=parsed.height_ofg_mm,
            phase_string=parsed.phase_string,
            current_a=parsed.current_a,
            ip_rating=parsed.ip_rating,
        )


# Singleton instance for lazy loading
_ocr_pipeline: OCRPipeline | None = None


def get_ocr_pipeline() -> OCRPipeline:
    """Get or create the singleton OCR pipeline instance."""
    global _ocr_pipeline
    if _ocr_pipeline is None:
        _ocr_pipeline = OCRPipeline()
    return _ocr_pipeline
