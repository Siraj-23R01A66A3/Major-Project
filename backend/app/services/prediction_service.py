from typing import Dict, Any, List
from app.ml.inference import InferenceEngine

class PredictionService:
    @staticmethod
    def predict(experiment_id: str, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")
        return InferenceEngine.predict_single(experiment_id, text.strip())

    @staticmethod
    def predict_batch(experiment_id: str, texts: List[str]) -> List[Dict[str, Any]]:
        clean_texts = [t.strip() for t in texts if t and t.strip()]
        if not clean_texts:
            raise ValueError("No valid non-empty texts provided for batch prediction.")
        return InferenceEngine.predict_batch(experiment_id, clean_texts)
