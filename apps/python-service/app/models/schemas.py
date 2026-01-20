from pydantic import BaseModel


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class Detection(BaseModel):
    label: str
    confidence: float
    bounding_box: BoundingBox
    class_id: int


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
