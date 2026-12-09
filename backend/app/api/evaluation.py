from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from app.database.models import ExperimentModel
from app.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])

@router.post("/{experiment_id}")
def evaluate_experiment(experiment_id: str):
    """Run Phase 3 evaluation on the held-out test split (Reference Image 2)."""
    try:
        return EvaluationService.evaluate_test_set(experiment_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/{experiment_id}/results")
def get_evaluation_results(experiment_id: str):
    """Retrieve test evaluation metrics and confusion matrix for an experiment."""
    exp = ExperimentModel.get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    test_metrics = exp.get("test_metrics")
    if not test_metrics:
        raise HTTPException(status_code=404, detail="Evaluation not yet completed for this experiment. Please run evaluation first.")
    return test_metrics
