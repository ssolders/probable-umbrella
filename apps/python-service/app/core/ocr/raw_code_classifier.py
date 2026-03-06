"""Classify short electrical codes from OCR text."""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


# Swedish electrical code mappings
RAW_CODE_MAP: dict[str, str] = {
    # Appliances
    "K": "refrigerator",
    "F": "freezer",
    "K/F": "fridge_freezer",
    "KF": "fridge_freezer",  # Without slash variant
    "U": "oven",
    "H": "cooktop",
    "DM": "dishwasher",
    "M": "microwave",
    "KM": "coffee_machine",
    "C": "coffee_machine",
    "TM": "washing_machine",
    "TT": "tumble_dryer",
    "TS": "drying_cabinet",
    "HT": "towel_dryer",
    # Outlet types
    "S": "cleaning",
    "SU": "controlled_outlet",
    "RS": "relay_controlled",
    "BL": "lighting_outlet",
    "B": "counter_lighting",
    "EA": "fixed_connection",
    "HL": "high_load",
    "FB": "windowsill",
    "GU": "floor_outlet",
    "TU": "ceiling_outlet",
    "VU": "wall_outlet",
    "UT": "outdoor",
    "BIL": "car_heater",
    # HVAC and utilities
    "VP": "heat_pump",
    "VVB": "water_heater",
    "CP": "circulation_pump",
    "DA": "operational_shutdown",
    "JA": "grounded_appliance",
    "PX": "project_specific",
    # Lighting and telecom
    "L": "lighting",
    "T": "telecom",
    "TV": "tv_outlet",
    "TEL": "telephone",
    "LAN": "network",
    "RJ45": "network",
    "RJ": "network",
}

# Common OCR misreadings and their corrections
OCR_CORRECTIONS: dict[str, str] = {
    "DlM": "DM",
    "D1M": "DM",
    "0M": "DM",
    "OM": "DM",
    "KlF": "K/F",
    "K1F": "K/F",
    "TMl": "TM",
    "TM1": "TM",
    "VVl3": "VVB",
    "VV13": "VVB",
    "RJ4S": "RJ45",
    "RJ4s": "RJ45",
}


class RawCodeClassifier:
    """Classify short electrical codes from OCR output."""

    def __init__(self, model_path: Path | None = None):
        """
        Initialize classifier.

        Uses dictionary lookup by default.
        Can load trained CNN model for fuzzy matching if available.

        Args:
            model_path: Optional path to trained model for fuzzy matching
        """
        self.code_map = RAW_CODE_MAP
        self.corrections = OCR_CORRECTIONS
        self.model = None

        if model_path and model_path.exists():
            self._load_model(model_path)

    def _load_model(self, model_path: Path) -> None:
        """Load trained model for fuzzy matching."""
        try:
            # Placeholder for future CNN model loading
            logger.info("Loading code classifier model from %s", model_path)
            # self.model = torch.load(model_path)
        except Exception as e:
            logger.warning("Failed to load code classifier model: %s", e)

    def classify(self, text: str) -> tuple[str | None, float]:
        """
        Classify a short text string as a raw code.

        Args:
            text: OCR-detected text to classify

        Returns:
            Tuple of (normalized_meaning, confidence) or (None, 0.0) if not recognized
        """
        if not text:
            return None, 0.0

        # Normalize: uppercase, strip whitespace and common noise
        normalized = self._normalize(text)

        if not normalized:
            return None, 0.0

        # Check OCR corrections first
        if normalized in self.corrections:
            corrected = self.corrections[normalized]
            if corrected in self.code_map:
                return self.code_map[corrected], 0.9  # Slightly lower confidence

        # Exact match
        if normalized in self.code_map:
            return self.code_map[normalized], 1.0

        # Try with slash variants
        slash_variant = self._try_slash_variant(normalized)
        if slash_variant and slash_variant in self.code_map:
            return self.code_map[slash_variant], 0.95

        # Fuzzy matching using Levenshtein distance
        best_match, best_score = self._fuzzy_match(normalized)
        if best_match and best_score >= 0.7:
            return self.code_map[best_match], best_score

        return None, 0.0

    def _normalize(self, text: str) -> str:
        """Normalize text for matching."""
        # Remove common noise characters including leading/trailing quotes and apostrophes
        cleaned = re.sub(r"^['\"`]+|['\"`]+$", "", text)  # Remove leading/trailing quotes
        cleaned = re.sub(r"[.,;:!?()\[\]{}<>]", "", cleaned)
        # Uppercase and strip
        cleaned = cleaned.strip().upper()
        # Remove spaces within short codes
        if len(cleaned) <= 6:
            cleaned = cleaned.replace(" ", "")
        return cleaned

    def _try_slash_variant(self, text: str) -> str | None:
        """Try to interpret text as a slash-separated code (e.g., KF -> K/F)."""
        if len(text) == 2 and text.isalpha():
            return f"{text[0]}/{text[1]}"
        return None

    def _fuzzy_match(self, text: str) -> tuple[str | None, float]:
        """
        Find best fuzzy match using Levenshtein distance.

        Args:
            text: Normalized text to match

        Returns:
            Tuple of (best_match_code, similarity_score)
        """
        if len(text) > 10:  # Skip long strings
            return None, 0.0

        best_match = None
        best_score = 0.0

        for code in self.code_map:
            score = self._similarity(text, code)
            if score > best_score:
                best_score = score
                best_match = code

        return best_match, best_score

    def _similarity(self, s1: str, s2: str) -> float:
        """
        Calculate similarity between two strings using Levenshtein distance.

        Returns value between 0 and 1, where 1 is identical.
        """
        if s1 == s2:
            return 1.0

        len1, len2 = len(s1), len(s2)
        if len1 == 0 or len2 == 0:
            return 0.0

        # Simple Levenshtein distance
        dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

        for i in range(len1 + 1):
            dp[i][0] = i
        for j in range(len2 + 1):
            dp[0][j] = j

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # deletion
                    dp[i][j - 1] + 1,      # insertion
                    dp[i - 1][j - 1] + cost,  # substitution
                )

        distance = dp[len1][len2]
        max_len = max(len1, len2)
        return 1.0 - (distance / max_len)

    def get_all_codes(self) -> dict[str, str]:
        """Return all supported codes and their meanings."""
        return self.code_map.copy()

    def is_valid_code(self, text: str) -> bool:
        """Check if text is a recognized code."""
        meaning, confidence = self.classify(text)
        return meaning is not None and confidence >= 0.7
