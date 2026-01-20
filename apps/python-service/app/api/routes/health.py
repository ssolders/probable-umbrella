from fastapi import APIRouter, Depends

from app.api.dependencies import get_detector
from app.core.detector import Detector
from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check(detector: Detector = Depends(get_detector)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=detector.is_loaded(),
        model_version=detector.model_version
    )
