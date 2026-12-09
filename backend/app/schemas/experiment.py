from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Union

class Hyperparameters(BaseModel):
    # LoRA / PEFT parameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None
    
    # Optimization parameters
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 128
    seed: int = 42
    fp16: bool = False

class ExperimentCreate(BaseModel):
    name: str
    base_model: str = "distilbert-base-uncased"
    method: str = "lora" # "lora", "head_tuning", "full_finetune"
    dataset_id: str
    split_id: str
    train_sample_size: Optional[int] = None # Minimal data e.g. 50, 100, 250, 500
    hyperparameters: Hyperparameters = Hyperparameters()

class EpochMetric(BaseModel):
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    val_macro_f1: float
    val_weighted_f1: float
    duration_seconds: float

class ConfusionMatrixData(BaseModel):
    labels: List[str]
    matrix: List[List[int]]

class TestMetrics(BaseModel):
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    per_class: Dict[str, Dict[str, float]] # {class_name: {precision, recall, f1, support}}
    confusion_matrix: ConfusionMatrixData
    misclassified_examples: List[Dict[str, Any]] = []

class ExperimentResponse(BaseModel):
    id: str
    name: str
    base_model: str
    method: str
    dataset_id: str
    split_id: str
    train_sample_size: Optional[int] = None
    hyperparameters: Dict[str, Any]
    trainable_params: Optional[int] = None
    total_params: Optional[int] = None
    trainable_percentage: Optional[float] = None
    training_duration_seconds: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    status: str
    epoch_metrics: List[Dict[str, Any]] = []
    validation_accuracy: Optional[float] = None
    validation_macro_f1: Optional[float] = None
    test_accuracy: Optional[float] = None
    test_macro_f1: Optional[float] = None
    test_weighted_f1: Optional[float] = None
    test_metrics: Optional[Dict[str, Any]] = None
    adapter_path: Optional[str] = None
    report_path: Optional[str] = None
    created_at: str
    updated_at: str
