import io

import fitz
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image

from app.api.dependencies import get_detector
from app.core.detector import Detector
from app.models.schemas import DetectionResponse, ErrorResponse

router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/tiff",
    "image/bmp",
    "application/pdf",
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tiff", "bmp", "pdf"}


def convert_pdf_to_image(pdf_bytes: bytes) -> bytes:
    """Convert first page of PDF to PNG image bytes."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[0]
    # Render at 2x resolution for better quality
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def is_pdf(content_type: str, filename: str) -> bool:
    """Check if file is a PDF based on content type or extension."""
    if content_type == "application/pdf":
        return True
    ext = filename.lower().split(".")[-1] if "." in filename else ""
    return ext == "pdf"


@router.post(
    "/detection/analyze",
    response_model=DetectionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def analyze_image(
    file: UploadFile = File(...),
    detector: Detector = Depends(get_detector),
) -> DetectionResponse:
    if not detector.is_loaded():
        raise HTTPException(
            status_code=500,
            detail="Detection model not loaded"
        )

    content_type = file.content_type or ""
    filename = file.filename or ""
    if content_type not in ALLOWED_CONTENT_TYPES:
        ext = filename.lower().split(".")[-1] if "." in filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Allowed: PNG, JPG, TIFF, BMP, PDF"
            )

    try:
        file_bytes = await file.read()

        if len(file_bytes) == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty file uploaded"
            )

        if is_pdf(content_type, filename):
            image_bytes = convert_pdf_to_image(file_bytes)
        else:
            image_bytes = file_bytes

        result = await detector.detect(image_bytes)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )
