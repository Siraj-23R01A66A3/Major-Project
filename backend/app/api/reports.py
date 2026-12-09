from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from typing import Dict, Any

from app.core.config import settings
from app.services.report_service import ReportService
from app.database.models import DatasetModel, ExperimentModel

router = APIRouter(tags=["Reports & Downloads"])

@router.get("/reports/{experiment_id}")
def get_or_generate_report(experiment_id: str):
    """Generate or retrieve academic project report in Markdown and metrics summary."""
    try:
        return ReportService.generate_experiment_report(experiment_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/reports/{experiment_id}/download")
def download_markdown_report(experiment_id: str):
    """Download academic research report markdown file."""
    rep = ReportService.generate_experiment_report(experiment_id)
    path = Path(rep["report_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file not found")
    return FileResponse(path, filename=path.name, media_type="text/markdown")

@router.get("/downloads/cleaned/{dataset_id}")
def download_cleaned_dataset(dataset_id: str):
    """Download cleaned dataset CSV."""
    ds = DatasetModel.get_by_id(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    path = Path(ds["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset file not found")
    return FileResponse(path, filename=path.name, media_type="text/csv")

@router.get("/downloads/confusion-matrix/{experiment_id}")
def download_confusion_matrix(experiment_id: str):
    """Download rendered confusion matrix plot."""
    rep = ReportService.generate_experiment_report(experiment_id)
    cm_img = rep.get("confusion_matrix_image")
    if not cm_img or not Path(cm_img).exists():
        raise HTTPException(status_code=404, detail="Confusion matrix image not available")
    return FileResponse(Path(cm_img), filename=Path(cm_img).name, media_type="image/png")
