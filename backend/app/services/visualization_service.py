import re
from collections import Counter
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional

from app.core.config import settings
from app.core.logging import logger
from app.database.models import DatasetModel, SplitModel, ExperimentModel

# Common English stopwords for word cloud / top term frequency visualization
STOPWORDS = {
    "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "by", "is", "are", "was", "were", "it", "this", "that", "from", "as", "be",
    "have", "has", "had", "not", "but", "what", "all", "were", "when", "we", "there",
    "can", "an", "your", "which", "their", "if", "will", "each", "about", "how",
    "up", "out", "them", "then", "she", "many", "some", "so", "these", "would",
    "other", "into", "more", "her", "two", "like", "him", "see", "time", "no", "reuters", "ap"
}

class VisualizationService:
    @staticmethod
    def get_dataset_visualizations(dataset_id: str) -> Dict[str, Any]:
        """Calculates real data distributions and statistics for interactive charts."""
        ds = DatasetModel.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")

        file_path = Path(ds["file_path"])
        # Read up to 25,000 rows for fast and statistically representative charts
        df = pd.read_csv(file_path, nrows=25000)
        
        text_col = ds.get("text_column") or df.columns[1] if len(df.columns) > 1 else df.columns[0]
        target_col = ds.get("target_column") or df.columns[0]
        mapping = ds.get("label_mapping") or {}

        # 1. Class Distribution Chart Data
        class_dist_data = []
        if target_col in df.columns:
            counts = df[target_col].value_counts().to_dict()
            total = len(df)
            for raw_lbl, count in counts.items():
                readable_label = mapping.get(str(raw_lbl), str(raw_lbl))
                class_dist_data.append({
                    "class": readable_label,
                    "count": int(count),
                    "percentage": round(count / total * 100, 2)
                })
        class_dist_data.sort(key=lambda x: x["count"], reverse=True)

        # 2. Missing Values Summary
        missing_data = []
        for col in df.columns:
            cnt = int(df[col].isna().sum())
            missing_data.append({
                "column": str(col),
                "missing": cnt,
                "present": len(df) - cnt,
                "percentage": round(cnt / len(df) * 100, 2)
            })

        # 3. Duplicate Records Summary
        exact_dups = int(df.duplicated().sum())
        text_dups = int(df.duplicated(subset=[text_col]).sum()) if text_col in df.columns else 0
        duplicate_data = [
            {"type": "Exact Duplicate Rows", "count": exact_dups, "unique": len(df) - exact_dups},
            {"type": "Duplicate Text Entries", "count": text_dups, "unique": len(df) - text_dups}
        ]

        # 4. Text Length Histogram
        text_lengths = []
        length_histogram = []
        length_by_class = []
        
        if text_col in df.columns:
            df["text_str"] = df[text_col].astype(str)
            df["char_len"] = df["text_str"].str.len()
            df["word_len"] = df["text_str"].str.split().str.len()
            
            # Histogram bins (10 equal bins up to 99th percentile)
            max_len = int(np.percentile(df["char_len"], 99))
            bins = np.linspace(0, max_len, 11)
            hist, bin_edges = np.histogram(df["char_len"], bins=bins)
            for i in range(len(hist)):
                length_histogram.append({
                    "bin": f"{int(bin_edges[i])}-{int(bin_edges[i+1])}",
                    "count": int(hist[i]),
                    "min": int(bin_edges[i]),
                    "max": int(bin_edges[i+1])
                })

            # 5. Length distribution by class
            if target_col in df.columns:
                grouped = df.groupby(target_col)["char_len"]
                for raw_lbl, group in grouped:
                    readable = mapping.get(str(raw_lbl), str(raw_lbl))
                    length_by_class.append({
                        "class": readable,
                        "mean_length": round(float(group.mean()), 1),
                        "median_length": float(group.median()),
                        "q25": float(group.quantile(0.25)),
                        "q75": float(group.quantile(0.75)),
                        "min": int(group.min()),
                        "max": int(group.max())
                    })

        # 6. Top Frequent Terms
        top_terms = []
        if text_col in df.columns:
            sample_texts = df["text_str"].head(2000).tolist()
            word_counter = Counter()
            for text in sample_texts:
                tokens = re.findall(r'\b[a-zA-Z]{3,15}\b', text.lower())
                filtered = [t for t in tokens if t not in STOPWORDS]
                word_counter.update(filtered)
            
            for word, freq in word_counter.most_common(20):
                top_terms.append({
                    "term": word,
                    "frequency": freq
                })

        return {
            "dataset_id": dataset_id,
            "dataset_name": ds["name"],
            "sample_size_analyzed": len(df),
            "class_distribution": class_dist_data,
            "missing_values": missing_data,
            "duplicates": duplicate_data,
            "length_histogram": length_histogram,
            "length_by_class": length_by_class,
            "top_terms": top_terms
        }

    @staticmethod
    def get_experiments_comparison() -> Dict[str, Any]:
        """Calculates comparison metrics across all logged experiments."""
        experiments = ExperimentModel.list_all()
        completed = [e for e in experiments if e["status"] == "completed"]
        
        comparison_table = []
        lora_vs_full_chart = []
        f1_vs_samples_chart = []
        param_efficiency_chart = []
        duration_chart = []

        for exp in completed:
            hp = exp.get("hyperparameters", {})
            comparison_table.append({
                "id": exp["id"],
                "name": exp["name"],
                "model": exp["base_model"],
                "method": exp["method"],
                "train_samples": exp["train_sample_size"] or "Full",
                "trainable_params": exp["trainable_params"],
                "total_params": exp["total_params"],
                "trainable_pct": exp["trainable_percentage"],
                "val_f1": exp["validation_macro_f1"],
                "test_accuracy": exp["test_accuracy"],
                "test_macro_f1": exp["test_macro_f1"],
                "test_weighted_f1": exp["test_weighted_f1"],
                "duration_seconds": exp["training_duration_seconds"],
                "status": exp["status"]
            })

            # Data for F1 vs Samples curve
            if exp.get("test_macro_f1") is not None:
                f1_vs_samples_chart.append({
                    "method": exp["method"],
                    "samples": exp["train_sample_size"] or "Full",
                    "sample_num": exp["train_sample_size"] if exp["train_sample_size"] else 10000,
                    "macro_f1": exp["test_macro_f1"],
                    "accuracy": exp["test_accuracy"]
                })

            # Data for Parameter efficiency
            if exp.get("trainable_params") is not None and exp.get("total_params") is not None:
                param_efficiency_chart.append({
                    "name": f"{exp['name']} ({exp['method']})",
                    "method": exp["method"],
                    "trainable": exp["trainable_params"],
                    "frozen": exp["total_params"] - exp["trainable_params"],
                    "trainable_pct": exp["trainable_percentage"]
                })

            # Data for training duration
            if exp.get("training_duration_seconds") is not None:
                duration_chart.append({
                    "name": exp["name"],
                    "method": exp["method"],
                    "duration_seconds": exp["training_duration_seconds"],
                    "memory_mb": exp.get("peak_memory_mb") or 0
                })

        # Sort curves
        f1_vs_samples_chart.sort(key=lambda x: (x["method"], x["sample_num"]))

        return {
            "total_experiments": len(experiments),
            "completed_experiments": len(completed),
            "comparison_table": comparison_table,
            "f1_vs_samples": f1_vs_samples_chart,
            "param_efficiency": param_efficiency_chart,
            "duration_chart": duration_chart
        }
