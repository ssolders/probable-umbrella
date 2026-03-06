"""Extract text regions around detected symbols."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TextROI:
    """Region of interest for text extraction."""

    image: np.ndarray
    x: int
    y: int
    width: int
    height: int
    detection_index: int  # Index of the associated detection
    textiness_score: float = 0.0

    @property
    def center(self) -> tuple[int, int]:
        """Get center point of the ROI."""
        return (self.x + self.width // 2, self.y + self.height // 2)


@dataclass
class DetectionInfo:
    """Minimal detection info for ROI extraction."""

    x: float  # Normalized x
    y: float  # Normalized y
    width: float  # Normalized width
    height: float  # Normalized height
    index: int


class ROIExtractor:
    """Extract candidate text regions around detected symbols."""

    def __init__(
        self,
        expansion_ratio: float = 0.5,
        max_distance_px: int = 100,
        min_roi_size: int = 20,
        search_directions: list[str] | None = None,
    ):
        """
        Initialize ROI extractor.

        Args:
            expansion_ratio: How much to expand bbox for text search
            max_distance_px: Maximum pixel distance for text search
            min_roi_size: Minimum ROI dimension in pixels
            search_directions: Directions to search for text ('right', 'below', 'left', 'above')
        """
        self.expansion_ratio = expansion_ratio
        self.max_distance_px = max_distance_px
        self.min_roi_size = min_roi_size
        self.search_directions = search_directions or ["right", "below", "above", "left"]

    def extract_text_rois(
        self,
        image: np.ndarray,
        detections: list[DetectionInfo],
    ) -> list[TextROI]:
        """
        Extract text candidate regions around each detection.

        Args:
            image: Full image as numpy array
            detections: List of detection info with normalized coordinates

        Returns:
            List of TextROI objects
        """
        img_height, img_width = image.shape[:2]
        rois: list[TextROI] = []

        for det in detections:
            # Convert normalized to pixel coordinates
            det_x = int(det.x * img_width)
            det_y = int(det.y * img_height)
            det_w = int(det.width * img_width)
            det_h = int(det.height * img_height)

            # Extract ROIs in each search direction
            for direction in self.search_directions:
                roi = self._extract_directional_roi(
                    image, det_x, det_y, det_w, det_h, direction, det.index
                )
                if roi is not None:
                    # Score how likely the ROI contains text
                    roi.textiness_score = self.score_textiness(roi.image)
                    rois.append(roi)

        return rois

    def _extract_directional_roi(
        self,
        image: np.ndarray,
        det_x: int,
        det_y: int,
        det_w: int,
        det_h: int,
        direction: str,
        detection_index: int,
    ) -> TextROI | None:
        """Extract ROI in a specific direction from detection."""
        img_height, img_width = image.shape[:2]

        # Calculate ROI bounds based on direction
        expansion = int(max(det_w, det_h) * self.expansion_ratio)
        roi_size = min(self.max_distance_px, max(expansion, self.min_roi_size))

        if direction == "right":
            x = det_x + det_w
            y = det_y - roi_size // 4
            w = roi_size
            h = det_h + roi_size // 2
        elif direction == "below":
            x = det_x - roi_size // 4
            y = det_y + det_h
            w = det_w + roi_size // 2
            h = roi_size
        elif direction == "above":
            x = det_x - roi_size // 4
            y = det_y - roi_size
            w = det_w + roi_size // 2
            h = roi_size
        elif direction == "left":
            x = det_x - roi_size
            y = det_y - roi_size // 4
            w = roi_size
            h = det_h + roi_size // 2
        else:
            return None

        # Clamp to image bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, img_width - x)
        h = min(h, img_height - y)

        # Check minimum size
        if w < self.min_roi_size or h < self.min_roi_size:
            return None

        # Extract ROI
        roi_image = image[y : y + h, x : x + w]

        if roi_image.size == 0:
            return None

        return TextROI(
            image=roi_image,
            x=x,
            y=y,
            width=w,
            height=h,
            detection_index=detection_index,
        )

    def score_textiness(self, roi: np.ndarray) -> float:
        """
        Score how likely a region contains text.

        Uses edge density and contrast as indicators.

        Args:
            roi: ROI image

        Returns:
            Score between 0 and 1
        """
        if roi.size == 0:
            return 0.0

        # Convert to grayscale if needed
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi

        # Calculate edge density using Canny
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Calculate contrast (standard deviation of pixel values)
        contrast = np.std(gray) / 128.0  # Normalize to ~1

        # Calculate horizontal edge ratio (text tends to have horizontal structure)
        sobel_h = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_v = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        h_energy = np.sum(np.abs(sobel_h))
        v_energy = np.sum(np.abs(sobel_v))
        h_ratio = h_energy / (h_energy + v_energy + 1e-6)

        # Combine scores
        score = (
            0.4 * min(edge_density * 5, 1.0)  # Edge density (normalized)
            + 0.3 * min(contrast, 1.0)         # Contrast
            + 0.3 * h_ratio                     # Horizontal edge ratio
        )

        return min(score, 1.0)

    def extract_expanded_roi(
        self,
        image: np.ndarray,
        det_x: int,
        det_y: int,
        det_w: int,
        det_h: int,
        expansion: int,
    ) -> np.ndarray:
        """
        Extract an expanded ROI around a detection.

        Args:
            image: Full image
            det_x, det_y: Detection top-left corner in pixels
            det_w, det_h: Detection size in pixels
            expansion: Pixels to expand in each direction

        Returns:
            Extracted ROI image
        """
        img_height, img_width = image.shape[:2]

        x1 = max(0, det_x - expansion)
        y1 = max(0, det_y - expansion)
        x2 = min(img_width, det_x + det_w + expansion)
        y2 = min(img_height, det_y + det_h + expansion)

        return image[y1:y2, x1:x2]
