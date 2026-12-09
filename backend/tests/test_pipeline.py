import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from app.core.config import settings
from app.services.cleaning_service import CleaningService
from app.schemas.dataset import CleanStepOptions
from app.ml.metrics import compute_classification_metrics
from app.ml.model_registry import list_supported_models, get_model_info
from app.ml.peft_config import create_lora_config

def test_supported_models_registry():
    """Verify supported models registry contains DistilBERT, BERT, RoBERTa."""
    models = list_supported_models()
    assert len(models) >= 3
    model_ids = [m["id"] for m in models]
    assert "distilbert-base-uncased" in model_ids
    assert "bert-base-uncased" in model_ids
    assert "roberta-base" in model_ids

def test_text_cleaning_pipeline():
    """Verify NLP text cleaning preserves punctuation while normalizing whitespace and HTML."""
    options = CleanStepOptions(
        handle_missing=True,
        missing_strategy="drop",
        handle_duplicates=True,
        duplicate_subset="text_only",
        handle_outliers=True,
        min_char_length=5,
        max_char_length=1000,
        remove_outliers=False,
        normalize_whitespace=True,
        remove_html=True,
        lowercase=False,
        remove_urls=True,
        preserve_punctuation=True,
        encode_labels=True,
        text_column="text",
        target_column="label"
    )
    raw = "<b>Breaking News:</b> NASA launches rocket!   Visit https://nasa.gov for updates."
    cleaned = CleaningService.clean_text_content(raw, options)
    assert "<b>" not in cleaned
    assert "https://" not in cleaned
    assert "Breaking News: NASA launches rocket!" in cleaned
    # Punctuation preserved
    assert "!" in cleaned
    assert ":" in cleaned

def test_classification_metrics_calculation():
    """Verify precision, recall, macro F1, and confusion matrix calculation."""
    y_true = [0, 1, 2, 0, 1, 2, 0, 1]
    y_pred = [0, 1, 2, 0, 2, 2, 0, 1]
    label_names = {0: "World", 1: "Sports", 2: "Business"}
    
    metrics = compute_classification_metrics(y_true, y_pred, label_names)
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "weighted_f1" in metrics
    assert "confusion_matrix" in metrics
    assert metrics["accuracy"] == 7 / 8 # 87.5%
    assert len(metrics["confusion_matrix"]["matrix"]) == 3
    assert len(metrics["per_class"]) == 3

def test_lora_peft_configuration():
    """Verify PEFT LoRA config attaches to query/value projections."""
    config = create_lora_config("distilbert-base-uncased", r=8, lora_alpha=16)
    assert config.r == 8
    assert config.lora_alpha == 16
    assert "q_lin" in config.target_modules
    assert "v_lin" in config.target_modules
