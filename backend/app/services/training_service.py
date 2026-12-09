import uuid
import threading
from typing import Dict, Any, List, Optional
from app.database.models import ExperimentModel, TrainingJobModel
from app.ml.trainer import TrainerEngine

class TrainingService:
    @staticmethod
    def start_training(experiment_id: str) -> Dict[str, Any]:
        exp = ExperimentModel.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")

        job_id = str(uuid.uuid4())
        job_record = {
            "id": job_id,
            "experiment_id": experiment_id,
            "status": "queued",
            "current_epoch": 0,
            "total_epochs": exp.get("hyperparameters", {}).get("epochs", 3),
            "current_step": 0,
            "total_steps": 0,
            "progress_percent": 0.0,
            "logs": f"Training job {job_id} queued for experiment '{exp['name']}'."
        }
        TrainingJobModel.create(job_record)
        ExperimentModel.update(experiment_id, {"status": "training"})

        # Launch background training thread
        thread = threading.Thread(
            target=TrainerEngine.train,
            args=(experiment_id, job_id),
            daemon=True
        )
        thread.start()

        return TrainingJobModel.get_by_id(job_id)

    @staticmethod
    def cancel_training(job_id: str) -> Dict[str, Any]:
        job = TrainingJobModel.get_by_id(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        
        TrainingJobModel.update(job_id, {"status": "cancelled"})
        TrainingJobModel.append_log(job_id, "Cancellation signal received.")
        ExperimentModel.update(job["experiment_id"], {"status": "cancelled"})
        return TrainingJobModel.get_by_id(job_id)

    @staticmethod
    def get_status(job_id: str) -> Dict[str, Any]:
        job = TrainingJobModel.get_by_id(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        return job

    @staticmethod
    def get_logs(job_id: str) -> str:
        job = TrainingJobModel.get_by_id(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        return job.get("logs") or ""
