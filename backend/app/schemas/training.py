from pydantic import BaseModel
from typing import Optional, List, Dict, Any

class TrainingJobStatus(BaseModel):
    id: str
    experiment_id: str
    status: str # queued, preparing_data, loading_model, training, validating, saving_model, completed, failed, cancelled
    current_epoch: int
    total_epochs: int
    current_step: int
    total_steps: int
    current_loss: Optional[float] = None
    current_val_f1: Optional[float] = None
    progress_percent: float
    logs: str = ""
    error_message: Optional[str] = None
    created_at: str
    updated_at: str

class StartTrainingRequest(BaseModel):
    experiment_id: str

class TrainingProgressUpdate(BaseModel):
    epoch: int
    total_epochs: int
    step: int
    total_steps: int
    loss: float
    val_loss: Optional[float] = None
    val_f1: Optional[float] = None
    status: str
    log_message: str
