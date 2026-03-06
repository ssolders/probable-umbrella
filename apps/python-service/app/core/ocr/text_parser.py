"""Parse structured text patterns from blueprint annotations."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ParsedText:
    """Structured data extracted from text."""

    raw_text: str
    height_ofg_mm: int | None = None  # Height above finished floor
    phase_string: str | None = None   # e.g., "3~", "1~"
    current_a: int | None = None      # e.g., 16, 32
    ip_rating: str | None = None      # e.g., "IP44", "IP65"
    device_id: str | None = None      # e.g., "U1", "DM2A"
    raw_code: str | None = None       # e.g., "DM", "K/F"


class TextParser:
    """Parse structured text patterns from blueprint annotations."""

    # Height patterns: "900 OFG", "1200mm", "900mm OFG", "h=900"
    HEIGHT_PATTERNS = [
        re.compile(r"(\d{3,4})\s*(?:mm)?\s*(?:OFG|öfg|ÖFG)", re.IGNORECASE),
        re.compile(r"h\s*[=:]\s*(\d{3,4})", re.IGNORECASE),
        re.compile(r"(\d{3,4})\s*mm", re.IGNORECASE),
    ]

    # Phase patterns: "3~", "1~", "3-fas", "1-fas"
    PHASE_PATTERNS = [
        re.compile(r"([13])\s*[~∼]"),
        re.compile(r"([13])\s*-?\s*(?:fas|phase)", re.IGNORECASE),
    ]

    # Current patterns: "16A", "32 A", "10A"
    CURRENT_PATTERN = re.compile(r"(\d{1,3})\s*A\b", re.IGNORECASE)

    # IP rating patterns: "IP44", "IP 65", "IP21"
    IP_PATTERN = re.compile(r"IP\s*(\d{2})", re.IGNORECASE)

    # Device ID patterns: "U1", "DM2A", "K1", "VP-1"
    DEVICE_ID_PATTERN = re.compile(r"\b([A-Z]{1,3}[-]?\d{1,2}[A-Z]?)\b", re.IGNORECASE)

    # Raw code pattern: standalone short codes
    RAW_CODE_PATTERN = re.compile(r"^([A-Z]{1,4}(?:/[A-Z]{1,2})?)$", re.IGNORECASE)

    def __init__(self):
        """Initialize text parser."""
        pass

    def parse(self, text: str) -> ParsedText:
        """
        Extract structured fields from text.

        Args:
            text: Raw text from OCR

        Returns:
            ParsedText with extracted fields
        """
        result = ParsedText(raw_text=text)

        if not text:
            return result

        # Clean text for parsing
        cleaned = text.strip()

        # Extract height
        result.height_ofg_mm = self._extract_height(cleaned)

        # Extract phase
        result.phase_string = self._extract_phase(cleaned)

        # Extract current
        result.current_a = self._extract_current(cleaned)

        # Extract IP rating
        result.ip_rating = self._extract_ip_rating(cleaned)

        # Extract device ID
        result.device_id = self._extract_device_id(cleaned)

        # Extract raw code if it looks like a standalone code
        result.raw_code = self._extract_raw_code(cleaned)

        return result

    def _extract_height(self, text: str) -> int | None:
        """Extract height in mm from text."""
        for pattern in self.HEIGHT_PATTERNS:
            match = pattern.search(text)
            if match:
                try:
                    height = int(match.group(1))
                    # Validate reasonable height range (100mm to 3000mm)
                    if 100 <= height <= 3000:
                        return height
                except ValueError:
                    continue
        return None

    def _extract_phase(self, text: str) -> str | None:
        """Extract phase string from text."""
        for pattern in self.PHASE_PATTERNS:
            match = pattern.search(text)
            if match:
                phase_num = match.group(1)
                return f"{phase_num}~"
        return None

    def _extract_current(self, text: str) -> int | None:
        """Extract current rating in amps from text."""
        match = self.CURRENT_PATTERN.search(text)
        if match:
            try:
                current = int(match.group(1))
                # Validate reasonable current range (1A to 125A)
                if 1 <= current <= 125:
                    return current
            except ValueError:
                pass
        return None

    def _extract_ip_rating(self, text: str) -> str | None:
        """Extract IP rating from text."""
        match = self.IP_PATTERN.search(text)
        if match:
            return f"IP{match.group(1)}"
        return None

    def _extract_device_id(self, text: str) -> str | None:
        """Extract device identifier from text."""
        match = self.DEVICE_ID_PATTERN.search(text)
        if match:
            device_id = match.group(1).upper()
            # Filter out common false positives
            if device_id not in ("IP44", "IP65", "IP21", "IP54"):
                return device_id
        return None

    def _extract_raw_code(self, text: str) -> str | None:
        """
        Extract raw code if text looks like a standalone electrical code.

        Only returns code if the entire text is a short code.
        """
        # Clean and check if it's a short standalone code
        cleaned = text.strip().upper()

        # Remove common suffixes/noise
        cleaned = re.sub(r"\s*\d+[AW]?\s*$", "", cleaned)  # Remove "16A" suffix
        cleaned = re.sub(r"\s*\d{3,4}\s*$", "", cleaned)   # Remove height suffix

        if len(cleaned) <= 5:
            match = self.RAW_CODE_PATTERN.match(cleaned)
            if match:
                return match.group(1).upper()

        return None

    def parse_multiple(self, texts: list[str]) -> list[ParsedText]:
        """Parse multiple text strings."""
        return [self.parse(text) for text in texts]
