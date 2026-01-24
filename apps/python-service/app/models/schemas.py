from pydantic import BaseModel


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class ComponentAttributes(BaseModel):
    """Detailed attributes for electrical components."""

    # Existing semantic fields
    function: str = "unknown"
    installation_type: str = "unknown"
    grounding_type: str = "unknown"
    outlet_count: str = "unknown"
    current_rating: str = "unknown"
    phase_type: str = "unknown"
    polarity: str = "unknown"
    control_type: str = "unknown"

    # OCR-extracted fields
    raw_code: str | None = None           # e.g., "DM", "K/F"
    raw_code_meaning: str | None = None   # e.g., "dishwasher"
    device_id: str | None = None          # e.g., "U1", "DM2"
    height_ofg_mm: int | None = None      # Height above finished floor
    phase_string: str | None = None       # e.g., "3~"
    current_a: int | None = None          # e.g., 16, 32
    ip_rating: str | None = None          # e.g., "IP44"


class Detection(BaseModel):
    label: str
    confidence: float
    bounding_box: BoundingBox
    class_id: int
    attributes: ComponentAttributes | None = None


class DetectionResponse(BaseModel):
    success: bool
    image_width: int
    image_height: int
    detections: list[Detection]
    processing_time_ms: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
