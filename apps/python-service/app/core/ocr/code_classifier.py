"""CNN-based raw_code classifier using MobileNetV3-Small.

Replaces dictionary-based classification with a trained image classifier
that operates on expanded crops around YOLO detections. Falls back to the
dictionary-based RawCodeClassifier when no trained model is available.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Default model search paths (relative to service root)
_MODEL_SEARCH_PATHS = [
    "training/data/classifier_dataset/model/code_classifier_best.pt",
    "training/model/code_classifier_best.pt",
    "models/code_classifier_best.pt",
]


class CodeClassifier:
    """Classify raw_code from image crops using a trained CNN model.

    Falls back to the dictionary-based RawCodeClassifier if no model is found.
    """

    def __init__(self, model_path: Path | None = None):
        self._model = None
        self._class_labels: list[str] = []
        self._crop_size: int = 128
        self._transform = None
        self._device = None
        self._fallback = None  # Lazy-loaded RawCodeClassifier

        if model_path:
            self._load_model(model_path)
        else:
            self._try_auto_load()

    def _try_auto_load(self) -> None:
        """Try to find and load a model from default search paths."""
        service_root = Path(__file__).parent.parent.parent.parent
        for rel_path in _MODEL_SEARCH_PATHS:
            model_path = service_root / rel_path
            if model_path.exists():
                self._load_model(model_path)
                return

        logger.info("No trained code classifier model found, using dictionary fallback")

    def _load_model(self, model_path: Path) -> None:
        """Load a trained model checkpoint."""
        try:
            import torch
            from torchvision import models, transforms

            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
            self._class_labels = checkpoint["class_labels"]
            self._crop_size = checkpoint.get("crop_size", 128)
            num_classes = checkpoint["num_classes"]

            # Rebuild model architecture
            model = models.mobilenet_v3_small(weights=None)
            in_features = model.classifier[0].in_features
            model.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_features, 256),
                torch.nn.Hardswish(),
                torch.nn.Dropout(p=0.3),
                torch.nn.Linear(256, num_classes),
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            # Select device
            if torch.backends.mps.is_available():
                self._device = torch.device("mps")
            elif torch.cuda.is_available():
                self._device = torch.device("cuda")
            else:
                self._device = torch.device("cpu")

            self._model = model.to(self._device)

            self._transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self._crop_size, self._crop_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

            logger.info(
                "Loaded code classifier from %s (%d classes, val_acc=%.3f)",
                model_path,
                num_classes,
                checkpoint.get("val_acc", 0),
            )

        except Exception as e:
            logger.warning("Failed to load code classifier model: %s", e)
            self._model = None

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    def _get_fallback(self):
        """Lazy-load the dictionary-based fallback classifier."""
        if self._fallback is None:
            from app.core.ocr.raw_code_classifier import RawCodeClassifier
            self._fallback = RawCodeClassifier()
        return self._fallback

    def classify_crop(
        self,
        crop: np.ndarray,
        min_confidence: float = 0.7,
    ) -> tuple[str | None, float]:
        """Classify a raw_code from an image crop.

        Args:
            crop: RGB image crop (numpy array, any size)
            min_confidence: Minimum confidence to accept a prediction

        Returns:
            (code, confidence) or (None, 0.0) if below threshold
        """
        if self._model is None:
            return None, 0.0

        import torch

        try:
            tensor = self._transform(crop).unsqueeze(0).to(self._device)

            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1)
                confidence, predicted = probs.max(1)

            conf = confidence.item()
            class_idx = predicted.item()
            code = self._class_labels[class_idx]

            # "none" class means no code detected
            if code == "none":
                return None, 1.0 - conf

            if conf < min_confidence:
                return None, conf

            # Map filesystem-safe names back to real codes
            code = code.replace("_", "/")
            return code, conf

        except Exception as e:
            logger.debug("Code classifier inference failed: %s", e)
            return None, 0.0

    def classify_text(self, text: str) -> tuple[str | None, float]:
        """Classify raw_code from OCR text using dictionary fallback.

        This is used for text that was already extracted by OCR.
        """
        return self._get_fallback().classify(text)

    def get_code_meaning(self, code: str) -> str | None:
        """Get the meaning of a raw_code using the dictionary."""
        meaning, _ = self._get_fallback().classify(code)
        return meaning

    def get_all_codes(self) -> dict[str, str]:
        """Return all supported codes and their meanings."""
        return self._get_fallback().get_all_codes()


# Singleton
_code_classifier: CodeClassifier | None = None


def get_code_classifier() -> CodeClassifier:
    """Get or create the singleton CodeClassifier instance."""
    global _code_classifier
    if _code_classifier is None:
        _code_classifier = CodeClassifier()
    return _code_classifier
