from pydantic import BaseModel
from typing import Optional, List, Dict, Any

class SinglePredictionRequest(BaseModel):
    experiment_id: str
    text: str

class BatchPredictionRequest(BaseModel):
    experiment_id: str
    texts: List[str]

class PredictionScore(BaseModel):
    label: str
    score: float

class PredictionResult(BaseModel):
    text: str
    predicted_label: str
    confidence: float
    probabilities: List[PredictionScore]

class BatchPredictionResponse(BaseModel):
    experiment_id: str
    results: List[PredictionResult]
    total_processed: int
