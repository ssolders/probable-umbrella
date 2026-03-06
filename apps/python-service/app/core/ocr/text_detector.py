"""Tesseract OCR integration for text detection and recognition."""

from __future__ import annotations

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


def isolate_color_channel(image: np.ndarray) -> np.ndarray | None:
    """Isolate orange/red text from blueprint using HSV masking.

    Letter codes in Swedish floorplans are typically printed in
    orange or red ink. Extracting this channel before grayscale
    conversion significantly improves OCR on these characters.

    Returns a grayscale image with isolated text, or None if input
    is already grayscale.
    """
    import cv2

    if len(image.shape) != 3:
        return None

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Orange/red range (hue wraps around 0/180 in OpenCV)
    mask_low = cv2.inRange(hsv, (0, 80, 80), (15, 255, 255))
    mask_high = cv2.inRange(hsv, (160, 80, 80), (180, 255, 255))
    # Also capture orange tones
    mask_orange = cv2.inRange(hsv, (15, 80, 80), (30, 255, 255))

    mask = mask_low | mask_high | mask_orange

    # Dilate slightly to connect broken strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Check if enough pixels matched (at least 0.1% of image)
    if np.count_nonzero(mask) < image.shape[0] * image.shape[1] * 0.001:
        return None

    # Invert: white background, dark text
    result = 255 - mask
    return result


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

        # Try color isolation first (orange/red letter codes)
        color_isolated = isolate_color_channel(image)

        # Convert to grayscale for standard OCR
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Upscale ROI crops more aggressively, full images less
        h, w = gray.shape[:2]
        is_small_roi = max(h, w) < 500
        scale_factor = 5.0 if is_small_roi else 2.0
        scaled = False

        if max(h, w) < 4000:
            new_w, new_h = int(w * scale_factor), int(h * scale_factor)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            if color_isolated is not None:
                color_isolated = cv2.resize(
                    color_isolated, (new_w, new_h), interpolation=cv2.INTER_CUBIC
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

        # Build list of images to OCR — color-isolated first (higher priority)
        binaries = []
        if color_isolated is not None:
            binaries.append(color_isolated)
        binaries.extend([binary1, binary2, binary3])

        for binary in binaries:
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

        # Try color isolation on the ROI
        color_isolated = isolate_color_channel(roi)

        # Convert to grayscale
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        # Upscale significantly for single char detection
        h, w = gray.shape[:2]
        scale_factor = 6.0
        new_w, new_h = int(w * scale_factor), int(h * scale_factor)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        if color_isolated is not None:
            color_isolated = cv2.resize(
                color_isolated, (new_w, new_h), interpolation=cv2.INTER_CUBIC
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

        binaries = []
        if color_isolated is not None:
            binaries.append(color_isolated)
        binaries.extend([binary1, binary2])

        for binary_idx, binary in enumerate(binaries):
            for config_idx, config in enumerate(configs):
                try:
                    data = pytesseract.image_to_data(
                        binary, config=config, output_type=pytesseract.Output.DICT
                    )

                    n_boxes = len(data['text'])
                    for i in range(n_boxes):
                        text = data['text'][i].strip().upper()
                        conf = int(data['conf'][i])

                        if not text or conf < 0:
                            continue

                        # Only single or double chars
                        if len(text) > 3:
                            continue

                        logger.debug("Single char candidate: '%s' conf=%d (bin=%d, cfg=%d)",
                                    text, conf, binary_idx, config_idx)

                        # conf=0 means Tesseract detected something but has no
                        # confidence score — treat as low confidence, not medium
                        if conf == 0:
                            confidence = 0.25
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
