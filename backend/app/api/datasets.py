from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from typing import List, Optional
from pathlib import Path
import shutil
import uuid

from app.core.config import settings
from app.core.security import sanitize_filename
from app.database.models import DatasetModel, SplitModel
from app.services.dataset_service import DatasetService
from app.services.cleaning_service import CleaningService
from app.services.visualization_service import VisualizationService
from app.services.splitting_service import SplittingService
from app.schemas.dataset import CleanStepOptions, SplitRequest

router = APIRouter(prefix="/datasets", tags=["Datasets"])

@router.get("")
def list_datasets():
    """List all registered datasets."""
    # Ensure default dataset (e.g. AG News from user upload) is initialized
    DatasetService.initialize_default_dataset()
    return DatasetModel.list_all()

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...), name: Optional[str] = Form(None)):
    """Upload a dataset or archive (ZIP, CSV, TSV, JSON)."""
    sanitized = sanitize_filename(file.filename)
    suffix = Path(sanitized).suffix.lower()
    
    if suffix not in [".csv", ".tsv", ".json", ".zip", ".txt"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {suffix}. Allowed: .zip, .csv, .tsv, .json, .txt")

    upload_path = settings.UPLOADS_DIR / f"{uuid.uuid4().hex[:6]}_{sanitized}"
    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    dataset_name = name or Path(sanitized).stem.replace("_", " ").title()

    if suffix == ".zip":
        registered = DatasetService.process_zip_file(upload_path, dataset_name)
        if not registered:
            raise HTTPException(status_code=400, detail="No valid text datasets (.csv, .tsv, .json, .txt) found in ZIP archive.")
        return {"message": f"Successfully extracted and registered {len(registered)} datasets", "datasets": registered}
    else:
        # Move single file to raw dir
        raw_path = settings.RAW_DIR / sanitized
        shutil.copy2(upload_path, raw_path)
        ds = DatasetService.register_dataset_file(raw_path, dataset_name)
        return ds

@router.get("/{dataset_id}")
def get_dataset(dataset_id: str):
    """Retrieve detailed dataset summary and column stats."""
    try:
        return DatasetService.get_summary(dataset_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/{dataset_id}/preview")
def preview_dataset(dataset_id: str, limit: int = Query(20, ge=1, le=100)):
    """Preview first records of dataset."""
    try:
        return DatasetService.get_preview(dataset_id, limit=limit)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/{dataset_id}/config")
def update_dataset_config(dataset_id: str, text_col: str, target_col: str, task_type: str = "text_classification"):
    """Update user selection of text and target label columns."""
    try:
        return DatasetService.update_config(dataset_id, text_col, target_col, task_type)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/{dataset_id}/clean")
def clean_dataset(dataset_id: str, options: CleanStepOptions):
    """Execute the complete 8-step data preparation pipeline (Reference Image 1)."""
    try:
        return CleaningService.execute_cleaning_pipeline(dataset_id, options)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/{dataset_id}/visualizations")
def get_visualizations(dataset_id: str):
    """Get chart distributions and statistics (Reference Image 1)."""
    try:
        return VisualizationService.get_dataset_visualizations(dataset_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/{dataset_id}/split")
def split_dataset(dataset_id: str, request: SplitRequest):
    """Split dataset into reproducible train, validation, and test subsets (Reference Image 2)."""
    try:
        return SplittingService.create_split(dataset_id, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/{dataset_id}/splits")
def list_dataset_splits(dataset_id: str):
    """List all saved splits for a dataset."""
    return SplitModel.get_by_dataset(dataset_id)
