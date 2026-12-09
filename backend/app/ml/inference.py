import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any, List, Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

from app.core.config import settings
from app.core.logging import logger
from app.database.models import ExperimentModel, DatasetModel

# In-memory model cache for fast real-time inference
_LOADED_MODELS: Dict[str, Any] = {}
_LOADED_TOKENIZERS: Dict[str, Any] = {}

class InferenceEngine:
    @staticmethod
    def get_or_load_model(experiment_id: str):
        """Loads and caches the model and tokenizer for an experiment."""
        if experiment_id in _LOADED_MODELS:
            return _LOADED_MODELS[experiment_id], _LOADED_TOKENIZERS[experiment_id]

        exp = ExperimentModel.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_model_name = exp["base_model"]
        method = exp["method"]
        adapter_path = exp.get("adapter_path")
        
        # Load dataset to get class count
        ds = DatasetModel.get_by_id(exp["dataset_id"])
        num_labels = len(ds.get("label_mapping", {})) or 4

        tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        if method == "lora" and adapter_path and Path(adapter_path).exists():
            base_model = AutoModelForSequenceClassification.from_pretrained(
                base_model_name,
                num_labels=num_labels
            )
            model = PeftModel.from_pretrained(base_model, adapter_path)
        elif adapter_path and Path(adapter_path).exists():
            model = AutoModelForSequenceClassification.from_pretrained(adapter_path)
        else:
            # Fallback to base model initialized for classification
            model = AutoModelForSequenceClassification.from_pretrained(
                base_model_name,
                num_labels=num_labels
            )

        model.to(device)
        model.eval()

        _LOADED_MODELS[experiment_id] = model
        _LOADED_TOKENIZERS[experiment_id] = tokenizer
        return model, tokenizer

    @staticmethod
    def predict_single(experiment_id: str, text: str) -> Dict[str, Any]:
        """Runs text intelligence prediction for a single sentence/paragraph."""
        exp = ExperimentModel.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")

        ds = DatasetModel.get_by_id(exp["dataset_id"])
        label_mapping = ds.get("label_mapping") or {}
        # Ensure mapping keys are integers
        id_to_label = {int(k): str(v) for k, v in label_mapping.items()}

        model, tokenizer = InferenceEngine.get_or_load_model(experiment_id)
        device = next(model.parameters()).device

        inputs = tokenizer(
            text,
            max_length=settings.MAX_SEQUENCE_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()

        pred_id = int(probs.argmax())
        confidence = float(probs[pred_id])
        predicted_label = id_to_label.get(pred_id, str(pred_id))

        probabilities = []
        for idx, prob in enumerate(probs):
            lbl_name = id_to_label.get(idx, str(idx))
            probabilities.append({
                "label": lbl_name,
                "score": round(float(prob), 4)
            })

        probabilities.sort(key=lambda x: x["score"], reverse=True)

        return {
            "text": text,
            "predicted_label": predicted_label,
            "confidence": round(confidence, 4),
            "probabilities": probabilities
        }

    @staticmethod
    def predict_batch(experiment_id: str, texts: List[str]) -> List[Dict[str, Any]]:
        """Runs batch inference efficiently."""
        results = []
        for text in texts:
            if text.strip():
                res = InferenceEngine.predict_single(experiment_id, text.strip())
                results.append(res)
        return results
