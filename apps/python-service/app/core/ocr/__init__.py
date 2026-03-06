"""OCR package for extracting text attributes from electrical blueprints."""

from __future__ import annotations

from app.core.ocr.preprocessor import OCRPreprocessor
from app.core.ocr.text_detector import TextDetector, TextDetection
from app.core.ocr.raw_code_classifier import RawCodeClassifier, RAW_CODE_MAP
from app.core.ocr.text_parser import TextParser, ParsedText
from app.core.ocr.roi_extractor import ROIExtractor, TextROI
from app.core.ocr.text_associator import TextAssociator, ParsedTextWithLocation

__all__ = [
    "OCRPreprocessor",
    "TextDetector",
    "TextDetection",
    "RawCodeClassifier",
    "RAW_CODE_MAP",
    "TextParser",
    "ParsedText",
    "ROIExtractor",
    "TextROI",
    "TextAssociator",
    "ParsedTextWithLocation",
]
