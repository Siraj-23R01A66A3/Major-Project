from typing import Dict, Any, List

SUPPORTED_MODELS: Dict[str, Dict[str, Any]] = {
    "distilbert-base-uncased": {
        "id": "distilbert-base-uncased",
        "name": "DistilBERT Base (Uncased)",
        "family": "distilbert",
        "total_params": 66955010,
        "base_params": 66362880,
        "max_length": 512,
        "recommended_max_length": 128,
        "lora_target_modules": ["q_lin", "v_lin"],
        "recommended_lr_head": 1e-3,
        "recommended_lr_lora": 2e-4,
        "recommended_lr_full": 2e-5,
        "description": "Distilled version of BERT. 40% smaller, 60% faster, retains 97% of language understanding capabilities. Excellent for resource-efficient text intelligence."
    },
    "bert-base-uncased": {
        "id": "bert-base-uncased",
        "name": "BERT Base (Uncased)",
        "family": "bert",
        "total_params": 109482240,
        "base_params": 108310272,
        "max_length": 512,
        "recommended_max_length": 128,
        "lora_target_modules": ["query", "value"],
        "recommended_lr_head": 1e-3,
        "recommended_lr_lora": 2e-4,
        "recommended_lr_full": 2e-5,
        "description": "Standard bidirectional encoder representations from transformers. 12 layers, 768 hidden dimensions, 110M parameters."
    },
    "roberta-base": {
        "id": "roberta-base",
        "name": "RoBERTa Base",
        "family": "roberta",
        "total_params": 124645632,
        "base_params": 124052736,
        "max_length": 512,
        "recommended_max_length": 128,
        "lora_target_modules": ["query", "value"],
        "recommended_lr_head": 1e-3,
        "recommended_lr_lora": 2e-4,
        "recommended_lr_full": 1e-5,
        "description": "Robustly optimized BERT approach with dynamic masking and full-sentence inputs. 125M parameters."
    }
}

def get_model_info(model_id: str) -> Dict[str, Any]:
    if model_id not in SUPPORTED_MODELS:
        raise ValueError(f"Model '{model_id}' is not in supported models: {list(SUPPORTED_MODELS.keys())}")
    return SUPPORTED_MODELS[model_id]

def list_supported_models() -> List[Dict[str, Any]]:
    return list(SUPPORTED_MODELS.values())
