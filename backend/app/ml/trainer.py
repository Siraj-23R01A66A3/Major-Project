import time
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from peft import get_peft_model, TaskType
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from app.core.config import settings
from app.core.logging import logger
from app.database.models import ExperimentModel, TrainingJobModel, SplitModel, DatasetModel
from app.ml.peft_config import create_lora_config
from app.ml.metrics import compute_classification_metrics

class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

class TrainerEngine:
    @staticmethod
    def count_parameters(model) -> (int, int, float):
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        pct = round((trainable / total) * 100, 3) if total > 0 else 0.0
        return trainable, total, pct

    @staticmethod
    def train(experiment_id: str, job_id: str):
        """
        Executes real parameter-efficient transfer learning model training.
        Supports:
        - Approach A: Classification-head tuning (frozen base)
        - Approach B: LoRA (PEFT adapters)
        - Approach C: Full fine-tuning
        """
        start_time = time.time()
        try:
            TrainingJobModel.update(job_id, {"status": "preparing_data", "progress_percent": 5.0})
            TrainingJobModel.append_log(job_id, f"Initializing training for experiment: {experiment_id}")

            exp = ExperimentModel.get_by_id(experiment_id)
            if not exp:
                raise ValueError(f"Experiment {experiment_id} not found")

            split = SplitModel.get_by_id(exp["split_id"])
            if not split:
                raise ValueError(f"Split {exp['split_id']} not found")

            ds = DatasetModel.get_by_id(exp["dataset_id"])
            if not ds:
                raise ValueError(f"Dataset {exp['dataset_id']} not found")

            hp = exp.get("hyperparameters", {})
            batch_size = hp.get("batch_size", 8)
            epochs = hp.get("epochs", 3)
            learning_rate = hp.get("learning_rate", 2e-4)
            max_length = hp.get("max_length", 128)
            seed = hp.get("seed", 42)
            method = exp["method"]
            base_model_name = exp["base_model"]

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            TrainingJobModel.append_log(job_id, f"Using compute device: {device.type.upper()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

            # Load split data
            train_df = pd.read_csv(split["split_files"]["train"])
            val_df = pd.read_csv(split["split_files"]["val"])

            text_col = ds.get("text_column") or "text"
            target_col = "encoded_label" if "encoded_label" in train_df.columns else ds.get("target_column")

            # Minimal data sample size handling
            if exp.get("train_sample_size") and exp["train_sample_size"] < len(train_df):
                sample_size = exp["train_sample_size"]
                train_df = train_df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
                TrainingJobModel.append_log(job_id, f"Subsampled training set to {sample_size} examples for few-shot evaluation.")

            # Automatically build and verify contiguous 0-indexed labels [0, num_labels - 1]
            unique_raw_labels = sorted(
                list(set(train_df[target_col].dropna().unique()).union(set(val_df[target_col].dropna().unique()))),
                key=lambda x: str(x)
            )
            num_labels = len(unique_raw_labels)

            label_to_id = {}
            for idx, raw_val in enumerate(unique_raw_labels):
                label_to_id[raw_val] = idx
                label_to_id[str(raw_val)] = idx
                try:
                    label_to_id[int(raw_val)] = idx
                except (ValueError, TypeError):
                    pass

            existing_mapping = ds.get("label_mapping") or {}
            id_to_label = {}
            for raw_val, idx in label_to_id.items():
                if idx not in id_to_label:
                    readable = existing_mapping.get(str(raw_val), existing_mapping.get(raw_val, str(raw_val)))
                    id_to_label[idx] = str(readable)

            # Persist clean label mapping to dataset model
            DatasetModel.update(ds["id"], {"label_mapping": id_to_label})

            # Strictly map train and val targets to 0-indexed integers
            train_targets = [label_to_id.get(val, label_to_id.get(str(val), 0)) for val in train_df[target_col]]
            val_targets = [label_to_id.get(val, label_to_id.get(str(val), 0)) for val in val_df[target_col]]

            TrainingJobModel.append_log(job_id, f"Target classes: {num_labels} {id_to_label}. Loading tokenizer and foundation model: {base_model_name}")
            TrainingJobModel.update(job_id, {"status": "loading_model", "progress_percent": 15.0})

            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                base_model_name,
                num_labels=num_labels
            )

            # Apply Adaptation Method
            if method == "head_tuning":
                TrainingJobModel.append_log(job_id, "Applying Method A: Classification-Head Tuning (Freezing base transformer layers)")
                # Freeze base transformer
                for name, param in model.named_parameters():
                    if "classifier" not in name and "pre_classifier" not in name and "score" not in name:
                        param.requires_grad = False
            elif method == "lora":
                TrainingJobModel.append_log(job_id, f"Applying Method B: LoRA PEFT (rank={hp.get('lora_r', 8)}, alpha={hp.get('lora_alpha', 16)})")
                peft_config = create_lora_config(
                    model_name=base_model_name,
                    r=hp.get("lora_r", 8),
                    lora_alpha=hp.get("lora_alpha", 16),
                    lora_dropout=hp.get("lora_dropout", 0.05)
                )
                model = get_peft_model(model, peft_config)
            elif method == "full_finetune":
                TrainingJobModel.append_log(job_id, "Applying Method C: Full Fine-Tuning (All model weights unfrozen)")
                for param in model.parameters():
                    param.requires_grad = True
            else:
                raise ValueError(f"Unknown fine-tuning method: {method}")

            trainable_params, total_params, trainable_pct = TrainerEngine.count_parameters(model)
            TrainingJobModel.append_log(job_id, f"Parameter Efficiency: {trainable_params:,} trainable / {total_params:,} total ({trainable_pct}% trainable)")
            
            ExperimentModel.update(experiment_id, {
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_percentage": trainable_pct
            })

            model.to(device)

            # Cap validation size during epoch checkpoints for snappy CPU execution
            if len(val_df) > 250:
                val_df_eval = val_df.sample(n=250, random_state=42).reset_index(drop=True)
                val_targets_eval = [label_to_id.get(val, label_to_id.get(str(val), 0)) for val in val_df_eval[target_col]]
            else:
                val_df_eval = val_df
                val_targets_eval = val_targets

            train_dataset = TextDataset(train_df[text_col].astype(str).tolist(), train_targets, tokenizer, max_length)
            val_dataset = TextDataset(val_df_eval[text_col].astype(str).tolist(), val_targets_eval, tokenizer, max_length)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate, weight_decay=hp.get("weight_decay", 0.01))
            total_steps = len(train_loader) * epochs
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(total_steps * hp.get("warmup_ratio", 0.1)),
                num_training_steps=total_steps
            )

            TrainingJobModel.update(job_id, {
                "status": "training",
                "total_epochs": epochs,
                "total_steps": total_steps,
                "progress_percent": 20.0
            })

            epoch_metrics = []
            id_to_label = {int(k): str(v) for k, v in ds.get("label_mapping", {}).items()}

            global_step = 0
            for epoch in range(1, epochs + 1):
                # Check cancellation
                current_job = TrainingJobModel.get_by_id(job_id)
                if current_job and current_job.get("status") == "cancelled":
                    TrainingJobModel.append_log(job_id, "Training job cancelled by user.")
                    return

                model.train()
                running_loss = 0.0
                epoch_start = time.time()

                for step, batch in enumerate(train_loader):
                    # Check cancellation
                    if step % 20 == 0:
                        job_check = TrainingJobModel.get_by_id(job_id)
                        if job_check and job_check.get("status") == "cancelled":
                            TrainingJobModel.append_log(job_id, "Training job cancelled by user.")
                            return

                    optimizer.zero_grad()
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)

                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                    running_loss += loss.item()
                    global_step += 1

                    if step % 10 == 0 or step == len(train_loader) - 1:
                        avg_step_loss = running_loss / (step + 1)
                        progress = 20.0 + (global_step / total_steps) * 60.0
                        TrainingJobModel.update(job_id, {
                            "current_epoch": epoch,
                            "current_step": global_step,
                            "current_loss": round(avg_step_loss, 4),
                            "progress_percent": round(progress, 1)
                        })

                epoch_train_loss = running_loss / len(train_loader)

                # Validation phase
                TrainingJobModel.update(job_id, {"status": "validating"})
                model.eval()
                val_loss = 0.0
                val_preds = []
                val_trues = []

                with torch.no_grad():
                    for batch in val_loader:
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch["attention_mask"].to(device)
                        labels = batch["labels"].to(device)

                        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        val_loss += outputs.loss.item()

                        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                        val_preds.extend(preds)
                        val_trues.extend(labels.cpu().numpy())

                avg_val_loss = val_loss / len(val_loader)
                val_metrics = compute_classification_metrics(val_trues, val_preds, id_to_label)
                epoch_duration = time.time() - epoch_start

                metric_entry = {
                    "epoch": epoch,
                    "train_loss": round(epoch_train_loss, 4),
                    "val_loss": round(avg_val_loss, 4),
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics["weighted_f1"],
                    "duration_seconds": round(epoch_duration, 2)
                }
                epoch_metrics.append(metric_entry)

                TrainingJobModel.append_log(
                    job_id,
                    f"Epoch {epoch}/{epochs} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | Val Macro F1: {val_metrics['macro_f1']:.4f}"
                )
                TrainingJobModel.update(job_id, {
                    "current_val_f1": val_metrics["macro_f1"],
                    "status": "training"
                })

            # Saving Model
            TrainingJobModel.update(job_id, {"status": "saving_model", "progress_percent": 85.0})
            adapter_dir = settings.ADAPTERS_DIR / experiment_id
            adapter_dir.mkdir(parents=True, exist_ok=True)

            if method == "lora":
                model.save_pretrained(str(adapter_dir))
                tokenizer.save_pretrained(str(adapter_dir))
                TrainingJobModel.append_log(job_id, f"Saved PEFT LoRA adapter weights to: {adapter_dir}")
            else:
                model.save_pretrained(str(adapter_dir))
                tokenizer.save_pretrained(str(adapter_dir))
                TrainingJobModel.append_log(job_id, f"Saved fine-tuned model checkpoint to: {adapter_dir}")

            peak_mem = 0.0
            if torch.cuda.is_available():
                peak_mem = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

            total_duration = round(time.time() - start_time, 2)

            ExperimentModel.update(experiment_id, {
                "status": "completed",
                "epoch_metrics": epoch_metrics,
                "validation_accuracy": epoch_metrics[-1]["val_accuracy"] if epoch_metrics else None,
                "validation_macro_f1": epoch_metrics[-1]["val_macro_f1"] if epoch_metrics else None,
                "training_duration_seconds": total_duration,
                "peak_memory_mb": peak_mem,
                "adapter_path": str(adapter_dir)
            })

            TrainingJobModel.update(job_id, {
                "status": "completed",
                "progress_percent": 100.0,
                "logs": f"Training completed successfully in {total_duration}s."
            })
            TrainingJobModel.append_log(job_id, f"Training job completed successfully in {total_duration}s.")

        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            TrainingJobModel.update(job_id, {
                "status": "failed",
                "error_message": str(e)
            })
            ExperimentModel.update(experiment_id, {
                "status": "failed"
            })
            TrainingJobModel.append_log(job_id, f"Training ERROR: {str(e)}")
