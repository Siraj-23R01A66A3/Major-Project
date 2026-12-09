import os
from pathlib import Path
from pydantic import BaseModel, Field

class Settings(BaseModel):
    PROJECT_NAME: str = "Parameter-Efficient Transfer Learning for Text Intelligence"
    PROJECT_VERSION: str = "1.0.0"
    API_V1_STR: str = "/api"
    
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data"
    UPLOADS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "uploads"
    RAW_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    CLEANED_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "cleaned"
    SPLITS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "splits"
    
    STORAGE_DIR: Path = Path(__file__).resolve().parent.parent.parent / "storage"
    MODELS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "storage" / "models"
    ADAPTERS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "storage" / "adapters"
    REPORTS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "storage" / "reports"
    EXPORTS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "storage" / "exports"
    
    DB_PATH: Path = Path(__file__).resolve().parent.parent.parent / "storage" / "petl_experiments.db"
    
    ALLOWED_HOSTS: list[str] = ["*"]
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ]
    
    # ML Defaults
    DEFAULT_MODEL_NAME: str = "distilbert-base-uncased"
    MAX_SEQUENCE_LENGTH: int = 128
    BATCH_SIZE: int = 8
    DEFAULT_SEED: int = 42

settings = Settings()

# Ensure directories exist
for path in [
    settings.DATA_DIR,
    settings.UPLOADS_DIR,
    settings.RAW_DIR,
    settings.CLEANED_DIR,
    settings.SPLITS_DIR,
    settings.STORAGE_DIR,
    settings.MODELS_DIR,
    settings.ADAPTERS_DIR,
    settings.REPORTS_DIR,
    settings.EXPORTS_DIR,
]:
    path.mkdir(parents=True, exist_ok=True)
