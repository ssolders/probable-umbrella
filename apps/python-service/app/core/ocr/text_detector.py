"""Tesseract OCR integration for text detection and recognition."""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TextDetection:
    """Represents a detected text region with its content."""

    text: str
    bbox: tuple[tuple[float, float], ...]  # Four corner points
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        """Get the center point of the bounding box."""
        xs = [p[0] for p in self.bbox]
        ys = [p[1] for p in self.bbox]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    @property
    def width(self) -> float:
        """Get approximate width of the bounding box."""
        xs = [p[0] for p in self.bbox]
        return max(xs) - min(xs)

    @property
    def height(self) -> float:
        """Get approximate height of the bounding box."""
        ys = [p[1] for p in self.bbox]
        return max(ys) - min(ys)


class TextDetector:
    """Tesseract OCR wrapper for text detection and recognition."""

    def __init__(self):
        """Initialize Tesseract detector."""
        self._initialized = False

    def _ensure_initialized(self):
        """Ensure pytesseract is available."""
        if not self._initialized:
            try:
                import pytesseract
                # Test that tesseract is installed
                pytesseract.get_tesseract_version()
                logger.info("Tesseract OCR initialized successfully")
                self._initialized = True
            except Exception as e:
                logger.error("Tesseract not available: %s", e)
                raise

    def detect_text(
        self,
        image: np.ndarray,
        min_confidence: float = 0.5,
    ) -> list[TextDetection]:
        """
        Detect and recognize text in an image using Tesseract.

        Args:
            image: Input image (BGR or RGB)
            min_confidence: Minimum confidence threshold (0-1)

        Returns:
            List of TextDetection objects with text, bbox, and confidence
        """
        import cv2
        import pytesseract

        self._ensure_initialized()

        # Convert to grayscale for better OCR
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Upscale significantly for better small text detection
        h, w = gray.shape[:2]
        scale_factor = 3.0  # Higher scale for single chars
        scaled = False

        if max(h, w) < 4000:
            gray = cv2.resize(
                gray,
                (int(w * scale_factor), int(h * scale_factor)),
                interpolation=cv2.INTER_CUBIC
            )
            scaled = True

        # Try multiple preprocessing approaches and merge results
        detections: list[TextDetection] = []
        seen_keys: set[str] = set()  # Deduplication

        # Approach 1: Otsu's thresholding
        _, binary1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Approach 2: Inverted (for dark backgrounds)
        binary2 = cv2.bitwise_not(binary1)

        # Approach 3: Adaptive thresholding
        binary3 = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3
        )

        # Tesseract config: PSM 11 for sparse text
        config = r'--oem 3 --psm 11 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/~'

        for binary in [binary1, binary2, binary3]:
            try:
                data = pytesseract.image_to_data(
                    binary, config=config, output_type=pytesseract.Output.DICT
                )

                n_boxes = len(data['text'])
                for i in range(n_boxes):
                    text = data['text'][i].strip()
                    conf = int(data['conf'][i])

                    if not text or conf < 0:
                        continue

                    confidence = conf / 100.0
                    if confidence < min_confidence:
                        continue

                    x = data['left'][i]
                    y = data['top'][i]
                    bw = data['width'][i]
                    bh = data['height'][i]

                    if scaled:
                        x = x / scale_factor
                        y = y / scale_factor
                        bw = bw / scale_factor
                        bh = bh / scale_factor

                    # Create dedup key based on position and text
                    key = f"{text}_{int(x/10)}_{int(y/10)}"
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)

                    bbox = (
                        (x, y),
                        (x + bw, y),
                        (x + bw, y + bh),
                        (x, y + bh),
                    )

                    detections.append(
                        TextDetection(
                            text=text,
                            bbox=bbox,
                            confidence=confidence,
                        )
                    )
            except Exception as e:
                logger.debug("OCR pass failed: %s", e)
                continue

        return detections

    def detect_text_in_region(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        min_confidence: float = 0.5,
    ) -> list[TextDetection]:
        """
        Detect text in a specific region of the image.

        Args:
            image: Full image
            x, y: Top-left corner of region
            width, height: Size of region
            min_confidence: Minimum confidence threshold

        Returns:
            List of TextDetection objects with coordinates offset to full image
        """
        roi = image[y : y + height, x : x + width]

        if roi.size == 0:
            return []

        detections = self.detect_text(roi, min_confidence)

        for det in detections:
            offset_bbox = tuple(
                (p[0] + x, p[1] + y) for p in det.bbox
            )
            det.bbox = offset_bbox

        return detections

    def detect_single_chars_in_region(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        min_confidence: float = 0.3,
    ) -> list[TextDetection]:
        """
        Detect single characters in a small region using PSM 10.

        Optimized for detecting single letters like B, S next to symbols.

        Args:
            image: Full image
            x, y: Top-left corner of region
            width, height: Size of region
            min_confidence: Minimum confidence threshold

        Returns:
            List of TextDetection objects with coordinates offset to full image
        """
        import cv2
        import pytesseract

        self._ensure_initialized()

        roi = image[y : y + height, x : x + width]

        if roi.size == 0:
            return []

        # Convert to grayscale
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        # Upscale significantly for single char detection
        h, w = gray.shape[:2]
        scale_factor = 4.0
        gray = cv2.resize(
            gray,
            (int(w * scale_factor), int(h * scale_factor)),
            interpolation=cv2.INTER_CUBIC
        )

        detections: list[TextDetection] = []
        seen_keys: set[str] = set()

        # Binary thresholding variants
        _, binary1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary2 = cv2.bitwise_not(binary1)

        # PSM 8 = Treat the image as a single word
        # PSM 10 = Treat the image as a single character
        configs = [
            r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ',
            r'--oem 3 --psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ',
        ]

        for binary_idx, binary in enumerate([binary1, binary2]):
            for config_idx, config in enumerate(configs):
                try:
                    data = pytesseract.image_to_data(
                        binary, config=config, output_type=pytesseract.Output.DICT
                    )

                    n_boxes = len(data['text'])
                    found_any = False
                    for i in range(n_boxes):
                        text = data['text'][i].strip().upper()
                        conf = int(data['conf'][i])

                        if not text or conf < 0:
                            continue

                        # Only single or double chars
                        if len(text) > 3:
                            continue

                        found_any = True
                        logger.debug("Single char candidate: '%s' conf=%d (bin=%d, cfg=%d)",
                                    text, conf, binary_idx, config_idx)

                        # For PSM 8/10, Tesseract often returns 0 confidence
                        # which actually means "detected but no confidence score"
                        # Accept these as low-confidence detections
                        if conf == 0:
                            confidence = 0.5  # Treat as medium confidence
                        else:
                            confidence = conf / 100.0

                        if confidence < min_confidence:
                            continue

                        bx = data['left'][i] / scale_factor + x
                        by = data['top'][i] / scale_factor + y
                        bw = data['width'][i] / scale_factor
                        bh = data['height'][i] / scale_factor

                        key = f"{text}_{int(bx/5)}_{int(by/5)}"
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)

                        bbox = (
                            (bx, by),
                            (bx + bw, by),
                            (bx + bw, by + bh),
                            (bx, by + bh),
                        )

                        detections.append(
                            TextDetection(
                                text=text,
                                bbox=bbox,
                                confidence=confidence,
                            )
                        )
                except Exception:
                    continue

        return detections
