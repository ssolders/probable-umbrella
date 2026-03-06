from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_name: str = "best.pt"
    confidence_threshold: float = 0.25
    models_dir: str = "../../runs/detect/blueprint-symbols-v23/weights"

    # Attribute classification (CNN for raw_code + OCR for numeric fields)
    classify_attributes: bool = True

    class Config:
        env_file = ".env"


settings = Settings()
