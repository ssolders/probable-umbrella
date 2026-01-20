from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_name: str = "yolov8n.pt"
    confidence_threshold: float = 0.25
    models_dir: str = "models"

    class Config:
        env_file = ".env"


settings = Settings()
