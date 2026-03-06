"""OpenCV preprocessing to improve OCR accuracy on blueprint images."""

from __future__ import annotations

import cv2
import numpy as np


class OCRPreprocessor:
    """Preprocessing pipeline for blueprint images before OCR."""

    def __init__(
        self,
        adaptive_block_size: int = 11,
        adaptive_c: int = 2,
        morph_kernel_size: int = 2,
        remove_lines_threshold: int = 40,
    ):
        """
        Initialize preprocessor.

        Args:
            adaptive_block_size: Block size for adaptive thresholding (must be odd)
            adaptive_c: Constant subtracted from mean in adaptive thresholding
            morph_kernel_size: Kernel size for morphological operations
            remove_lines_threshold: Minimum line length to remove (in pixels)
        """
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.morph_kernel_size = morph_kernel_size
        self.remove_lines_threshold = remove_lines_threshold

    def preprocess(self, image: np.ndarray, remove_lines: bool = False) -> np.ndarray:
        """
        Apply preprocessing pipeline to image.

        Pipeline:
        1. Convert to grayscale
        2. Adaptive thresholding (handle varying backgrounds)
        3. Morphological operations (close small gaps in text)
        4. Optional: Remove horizontal/vertical lines (blueprint grid lines)

        Args:
            image: Input image (BGR or grayscale)
            remove_lines: Whether to remove long horizontal/vertical lines

        Returns:
            Preprocessed grayscale image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Apply adaptive thresholding for varying backgrounds
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.adaptive_block_size,
            self.adaptive_c,
        )

        # Morphological closing to connect small gaps in text
        kernel = np.ones(
            (self.morph_kernel_size, self.morph_kernel_size), np.uint8
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # Optional line removal
        if remove_lines:
            closed = self.remove_long_lines(closed)

        return closed

    def remove_long_lines(self, image: np.ndarray) -> np.ndarray:
        """
        Remove long horizontal and vertical lines that may interfere with OCR.

        Args:
            image: Binary image

        Returns:
            Image with long lines removed
        """
        result = image.copy()

        # Create horizontal kernel and detect horizontal lines
        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.remove_lines_threshold, 1)
        )
        horizontal_lines = cv2.morphologyEx(
            255 - image, cv2.MORPH_OPEN, horizontal_kernel
        )

        # Create vertical kernel and detect vertical lines
        vertical_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, self.remove_lines_threshold)
        )
        vertical_lines = cv2.morphologyEx(
            255 - image, cv2.MORPH_OPEN, vertical_kernel
        )

        # Remove detected lines by adding them back (they appear as black in binary)
        lines = cv2.add(horizontal_lines, vertical_lines)
        result = cv2.add(result, lines)

        return result

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Args:
            image: Input grayscale image

        Returns:
            Contrast-enhanced image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising to reduce noise while preserving edges.

        Args:
            image: Input image

        Returns:
            Denoised image
        """
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
