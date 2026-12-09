from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any

from app.services.prediction_service import PredictionService
from app.schemas.prediction import SinglePredictionRequest, BatchPredictionRequest, PredictionResult, BatchPredictionResponse

router = APIRouter(prefix="/predictions", tags=["Predictions"])

@router.post("", response_model=PredictionResult)
def predict_text(payload: SinglePredictionRequest):
    """Predict text intelligence class and confidence scores for a single text input."""
    try:
        return PredictionService.predict(payload.experiment_id, payload.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@router.post("/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest):
    """Run batch prediction on an array of sentences or paragraphs."""
    try:
        results = PredictionService.predict_batch(payload.experiment_id, payload.texts)
        return {
            "experiment_id": payload.experiment_id,
            "results": results,
            "total_processed": len(results)
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
