import uuid
from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List, Dict, Any, Optional

from app.database.models import ExperimentModel, TrainingJobModel
from app.services.training_service import TrainingService
from app.services.visualization_service import VisualizationService
from app.schemas.experiment import ExperimentCreate, ExperimentResponse
from app.schemas.training import StartTrainingRequest, TrainingJobStatus

router = APIRouter(tags=["Training & Experiments"])

@router.post("/experiments")
def create_experiment(payload: ExperimentCreate):
    """Create a new experiment record with model, adaptation method, and hyperparameters."""
    exp_id = str(uuid.uuid4())
    record = {
        "id": exp_id,
        "name": payload.name,
        "base_model": payload.base_model,
        "method": payload.method,
        "dataset_id": payload.dataset_id,
        "split_id": payload.split_id,
        "train_sample_size": payload.train_sample_size,
        "hyperparameters": payload.hyperparameters.model_dump(),
        "status": "queued"
    }
    return ExperimentModel.create(record)

@router.get("/experiments")
def list_experiments():
    """List all experiments ordered by creation time."""
    return ExperimentModel.list_all()

@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    """Retrieve full details of an experiment."""
    exp = ExperimentModel.get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exp

@router.get("/experiments/comparison/summary")
def get_experiments_comparison():
    """Retrieve multi-experiment comparison metrics, efficiency charts, and curves."""
    return VisualizationService.get_experiments_comparison()

@router.post("/training/start")
def start_training(payload: StartTrainingRequest):
    """Start asynchronous model training background worker."""
    try:
        return TrainingService.start_training(payload.experiment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/training/{job_id}/status")
def get_training_status(job_id: str):
    """Get active training job status, epoch progress, and loss."""
    try:
        return TrainingService.get_status(job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/training/{job_id}/logs")
def get_training_logs(job_id: str):
    """Get real-time console log stream from training job."""
    try:
        return {"logs": TrainingService.get_logs(job_id)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/training/{job_id}/cancel")
def cancel_training(job_id: str):
    """Safely cancel an active training job."""
    try:
        return TrainingService.cancel_training(job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
