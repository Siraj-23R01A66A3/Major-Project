import torch
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
from torch.utils.data import DataLoader

from app.core.config import settings
from app.core.logging import logger
from app.database.models import ExperimentModel, SplitModel, DatasetModel
from app.ml.trainer import TextDataset
from app.ml.inference import InferenceEngine
from app.ml.metrics import compute_classification_metrics

class EvaluationService:
    @staticmethod
    def evaluate_test_set(experiment_id: str) -> Dict[str, Any]:
        """
        Executes Phase 3 Model Testing & Evaluation from Reference Image 2:
        - Loads test split (never seen during training or validation)
        - Runs model predictions
        - Compares actual vs predicted labels
        - Computes test accuracy, macro F1, weighted F1, per-class metrics, confusion matrix
        - Identifies misclassified examples
        """
        exp = ExperimentModel.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")

        split = SplitModel.get_by_id(exp["split_id"])
        if not split:
            raise ValueError(f"Split {exp['split_id']} not found")

        ds = DatasetModel.get_by_id(exp["dataset_id"])
        if not ds:
            raise ValueError(f"Dataset {exp['dataset_id']} not found")

        test_path = Path(split["split_files"]["test"])
        test_df = pd.read_csv(test_path)

        text_col = ds.get("text_column") or "text"
        target_col = "encoded_label" if "encoded_label" in test_df.columns else ds.get("target_column")

        # Load model and tokenizer
        model, tokenizer = InferenceEngine.get_or_load_model(experiment_id)
        device = next(model.parameters()).device
        model.eval()

        id_to_label = {int(k): str(v) for k, v in ds.get("label_mapping", {}).items()}
        label_to_id = {}
        for idx, lbl in id_to_label.items():
            label_to_id[lbl] = idx
            label_to_id[str(lbl)] = idx
            label_to_id[str(idx)] = idx
            label_to_id[idx] = idx

        if len(test_df) > 500:
            test_df = test_df.sample(n=500, random_state=42).reset_index(drop=True)

        test_targets = [label_to_id.get(val, label_to_id.get(str(val), 0)) for val in test_df[target_col]]

        test_dataset = TextDataset(
            test_df[text_col].astype(str).tolist(),
            test_targets,
            tokenizer,
            max_length=settings.MAX_SEQUENCE_LENGTH
        )
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        y_preds = []
        y_trues = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

                y_preds.extend(preds)
                y_trues.extend(labels.cpu().numpy())

        id_to_label = {int(k): str(v) for k, v in ds.get("label_mapping", {}).items()}
        metrics = compute_classification_metrics(
            y_true=y_trues,
            y_pred=y_preds,
            label_names=id_to_label,
            texts=test_df[text_col].tolist(),
            max_misclassified=20
        )

        # Update experiment in DB
        ExperimentModel.update(experiment_id, {
            "test_accuracy": metrics["accuracy"],
            "test_macro_f1": metrics["macro_f1"],
            "test_weighted_f1": metrics["weighted_f1"],
            "test_metrics": metrics
        })

        return metrics
