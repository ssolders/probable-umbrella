"""Associate parsed text with nearest detected symbol."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.core.ocr.text_parser import ParsedText


@dataclass
class ParsedTextWithLocation:
    """Parsed text with its location in the image."""

    parsed: ParsedText
    center_x: float  # Center x in pixels
    center_y: float  # Center y in pixels
    width: float
    height: float
    confidence: float = 1.0


@dataclass
class DetectionWithBox:
    """Detection info for association."""

    index: int
    center_x: float  # Center x in pixels
    center_y: float  # Center y in pixels
    width: float
    height: float


@dataclass
class AssociatedText:
    """Text associated with a detection."""

    detection_index: int
    parsed_text: ParsedText
    distance: float
    confidence: float


class TextAssociator:
    """Associate parsed text with nearest detected symbol."""

    def __init__(
        self,
        max_distance_px: int = 300,
        prefer_above: bool = True,
    ):
        """
        Initialize text associator.

        Args:
            max_distance_px: Maximum distance to associate text with symbol
            prefer_above: Prefer text above or to left/right of symbol
                          (Swedish floorplans typically place codes above)
        """
        self.max_distance_px = max_distance_px
        self.prefer_above = prefer_above

    def associate(
        self,
        detections: list[DetectionWithBox],
        text_items: list[ParsedTextWithLocation],
    ) -> dict[int, list[AssociatedText]]:
        """
        Associate each text item with nearest detection.

        Uses detection-size-relative max distance: 3x the detection's
        larger dimension, clamped to self.max_distance_px.

        Args:
            detections: List of detection info with pixel coordinates
            text_items: List of parsed text with locations

        Returns:
            Dictionary mapping detection index to list of associated texts
        """
        associations: dict[int, list[AssociatedText]] = {
            det.index: [] for det in detections
        }

        for text_item in text_items:
            best_detection = None
            best_distance = float("inf")
            best_score = float("-inf")

            for det in detections:
                distance = self._distance(
                    (det.center_x, det.center_y),
                    (text_item.center_x, text_item.center_y),
                )

                # Tighter association: 3x detection size, capped at max
                det_size = max(det.width, det.height)
                effective_max = min(det_size * 3, self.max_distance_px)
                if distance > effective_max:
                    continue

                # Calculate association score
                score = self._association_score(
                    det, text_item, distance, effective_max
                )

                if score > best_score:
                    best_score = score
                    best_distance = distance
                    best_detection = det

            if best_detection is not None:
                associations[best_detection.index].append(
                    AssociatedText(
                        detection_index=best_detection.index,
                        parsed_text=text_item.parsed,
                        distance=best_distance,
                        confidence=text_item.confidence,
                    )
                )

        return associations

    def _distance(
        self,
        det_center: tuple[float, float],
        text_center: tuple[float, float],
    ) -> float:
        """Euclidean distance between detection center and text center."""
        dx = det_center[0] - text_center[0]
        dy = det_center[1] - text_center[1]
        return math.sqrt(dx * dx + dy * dy)

    def _association_score(
        self,
        det: DetectionWithBox,
        text: ParsedTextWithLocation,
        distance: float,
        effective_max: float | None = None,
    ) -> float:
        """
        Calculate score for associating text with detection.

        Higher score = better association.
        """
        max_dist = effective_max or self.max_distance_px
        # Base score from inverse distance
        distance_score = 1.0 - (distance / max_dist)

        # Direction bonus — Swedish floorplans place codes above or
        # to the upper-left/upper-right of the symbol
        direction_bonus = 0.0
        if self.prefer_above:
            dx = text.center_x - det.center_x
            dy = text.center_y - det.center_y

            if dy < 0:  # Text is above
                direction_bonus += 0.15
            if abs(dx) < det.width:  # Text is roughly aligned horizontally
                direction_bonus += 0.05

        # Size ratio bonus (prefer similarly-sized text)
        det_size = max(det.width, det.height)
        text_size = max(text.width, text.height)
        size_ratio = min(det_size, text_size) / max(det_size, text_size, 1)
        size_bonus = size_ratio * 0.1

        # Confidence bonus
        confidence_bonus = text.confidence * 0.1

        return distance_score + direction_bonus + size_bonus + confidence_bonus

    def merge_associations(
        self,
        associations: dict[int, list[AssociatedText]],
    ) -> dict[int, ParsedText]:
        """
        Merge multiple text associations for each detection into single result.

        Args:
            associations: Dictionary from associate()

        Returns:
            Dictionary mapping detection index to merged ParsedText
        """
        merged: dict[int, ParsedText] = {}

        for det_index, texts in associations.items():
            if not texts:
                continue

            # Start with empty ParsedText
            result = ParsedText(raw_text="")

            # Collect all raw texts
            raw_texts = []

            for assoc in sorted(texts, key=lambda t: t.distance):
                parsed = assoc.parsed_text
                raw_texts.append(parsed.raw_text)

                # Take first non-None value for each field
                if result.height_ofg_mm is None and parsed.height_ofg_mm is not None:
                    result.height_ofg_mm = parsed.height_ofg_mm

                if result.phase_string is None and parsed.phase_string is not None:
                    result.phase_string = parsed.phase_string

                if result.current_a is None and parsed.current_a is not None:
                    result.current_a = parsed.current_a

                if result.ip_rating is None and parsed.ip_rating is not None:
                    result.ip_rating = parsed.ip_rating

                if result.device_id is None and parsed.device_id is not None:
                    result.device_id = parsed.device_id

                if result.raw_code is None and parsed.raw_code is not None:
                    result.raw_code = parsed.raw_code

            result.raw_text = " | ".join(raw_texts)
            merged[det_index] = result

        return merged
