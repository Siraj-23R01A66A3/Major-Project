import os
import uuid
import shutil
import zipfile
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from app.core.config import settings
from app.core.logging import logger
from app.core.security import sanitize_filename, validate_safe_path
from app.database.models import DatasetModel

# Standard label mapping for well-known datasets like AG News
AG_NEWS_LABELS = {
    "1": "World",
    "2": "Sports",
    "3": "Business",
    "4": "Sci/Tech"
}

class DatasetService:
    @staticmethod
    def initialize_default_dataset():
        """Check if an uploaded archive or raw data exists and register it."""
        try:
            # Check user uploaded path
            user_upload_zip = Path(r"C:\Users\siraj\.gemini\antigravity\brain\e2409591-a6f9-49fd-8d45-59b4a677598d\.user_uploaded\media_1792581547745_279bb389.zip")
            dest_zip = settings.UPLOADS_DIR / "ag_news_dataset.zip"
            
            if user_upload_zip.exists() and not dest_zip.exists():
                shutil.copy2(user_upload_zip, dest_zip)
                logger.info(f"Copied user archive to {dest_zip}")

            # Check if datasets are already registered in DB
            existing = DatasetModel.list_all()
            if existing:
                return

            if dest_zip.exists():
                DatasetService.process_zip_file(dest_zip, "AG News Topic Classification")
        except Exception as e:
            logger.error(f"Error initializing default dataset: {e}")

    @staticmethod
    def process_zip_file(zip_path: Path, dataset_name: str) -> List[Dict[str, Any]]:
        """Safely extract zip and register discovered CSV/text datasets."""
        extract_dir = settings.RAW_DIR / f"extracted_{uuid.uuid4().hex[:8]}"
        extract_dir.mkdir(parents=True, exist_ok=True)
        
        registered = []
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for member in zf.namelist():
                # Prevent path traversal
                target_path = (extract_dir / member).resolve()
                if not str(target_path).startswith(str(extract_dir.resolve())):
                    raise ValueError(f"Path traversal detected in zip archive for member: {member}")
            zf.extractall(extract_dir)

        # Walk through extracted files
        for root, _, files in os.walk(extract_dir):
            for file in files:
                ext = Path(file).suffix.lower()
                if ext in [".csv", ".tsv", ".txt", ".json"]:
                    file_path = Path(root) / file
                    ds = DatasetService.register_dataset_file(
                        file_path=file_path,
                        name=f"{dataset_name} ({file})",
                        is_archive_child=True
                    )
                    registered.append(ds)
        return registered

    @staticmethod
    def register_dataset_file(file_path: Path, name: str, is_archive_child: bool = False) -> Dict[str, Any]:
        """Inspect and register a dataset file in SQLite database."""
        safe_path = validate_safe_path(file_path, settings.DATA_DIR)
        ext = safe_path.suffix.lower()
        
        # Read sample or full data using pandas
        if ext in [".csv", ".txt"]:
            df = pd.read_csv(safe_path, nrows=5000)
            # Count total lines efficiently
            with open(safe_path, 'rb') as f:
                total_rows = sum(1 for _ in f) - 1
            if total_rows < 0:
                total_rows = len(df)
        elif ext == ".tsv":
            df = pd.read_csv(safe_path, sep="\t", nrows=5000)
            with open(safe_path, 'rb') as f:
                total_rows = sum(1 for _ in f) - 1
            if total_rows < 0:
                total_rows = len(df)
        elif ext == ".json":
            df = pd.read_json(safe_path)
            total_rows = len(df)
        else:
            raise ValueError(f"Unsupported dataset format: {ext}")

        columns = list(df.columns)
        
        # Detect candidate text and target columns
        text_col = None
        target_col = None
        label_mapping = {}

        # Heuristics for AG News and general NLP text classification
        for col in columns:
            col_lower = str(col).lower()
            if col_lower in ["class index", "label", "category", "class", "target", "sentiment"]:
                target_col = col
            elif col_lower in ["description", "text", "content", "body", "sentence", "review"]:
                if text_col is None or col_lower in ["description", "text"]:
                    text_col = col
            elif col_lower in ["title", "headline", "summary"] and text_col is None:
                text_col = col

        # If AG News columns match
        if "Class Index" in columns:
            target_col = "Class Index"
            label_mapping = AG_NEWS_LABELS
            if "Description" in columns:
                text_col = "Description"
            elif "Title" in columns:
                text_col = "Title"

        # Fallback if not detected
        if not text_col and len(columns) > 1:
            # Pick longest average string column
            str_cols = [c for c in columns if df[c].dtype == object]
            if str_cols:
                text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
        if not target_col and len(columns) > 1:
            # Pick column with low unique count
            for c in columns:
                if c != text_col and df[c].nunique() <= 50:
                    target_col = c
                    break

        dataset_id = str(uuid.uuid4())
        record = {
            "id": dataset_id,
            "name": name,
            "filename": safe_path.name,
            "file_path": str(safe_path),
            "file_size_bytes": safe_path.stat().st_size,
            "row_count": total_rows,
            "columns": columns,
            "text_column": text_col,
            "target_column": target_col,
            "task_type": "text_classification",
            "label_mapping": label_mapping,
            "is_cleaned": False,
            "cleaning_history": []
        }
        
        return DatasetModel.create(record)

    @staticmethod
    def get_summary(dataset_id: str) -> Dict[str, Any]:
        ds = DatasetModel.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")
        
        file_path = Path(ds["file_path"])
        # Read sample for column stats
        df = pd.read_csv(file_path, nrows=10000)
        
        column_details = []
        for col in df.columns:
            missing_count = int(df[col].isna().sum())
            unique_count = int(df[col].nunique())
            sample_vals = df[col].dropna().head(3).tolist()
            # Convert non-serializable objects
            sample_vals = [str(x) if not isinstance(x, (int, float, str, bool)) else x for x in sample_vals]
            column_details.append({
                "name": str(col),
                "dtype": str(df[col].dtype),
                "missing_count": missing_count,
                "missing_percentage": round(missing_count / len(df) * 100, 2),
                "unique_count": unique_count,
                "sample_values": sample_vals
            })

        # Calculate label distribution if target_col exists
        target_col = ds.get("target_column")
        label_dist = {}
        if target_col and target_col in df.columns:
            counts = df[target_col].value_counts().to_dict()
            mapping = ds.get("label_mapping") or {}
            for k, v in counts.items():
                label_key = mapping.get(str(k), str(k))
                label_dist[str(label_key)] = int(v)

        return {
            "id": ds["id"],
            "name": ds["name"],
            "filename": ds["filename"],
            "file_size_bytes": ds["file_size_bytes"],
            "file_size_mb": round(ds["file_size_bytes"] / (1024 * 1024), 2),
            "row_count": ds["row_count"],
            "columns": ds["columns"],
            "column_details": column_details,
            "text_column": ds["text_column"],
            "target_column": ds["target_column"],
            "task_type": ds["task_type"],
            "label_distribution": label_dist,
            "is_cleaned": bool(ds["is_cleaned"]),
            "cleaning_history": ds["cleaning_history"],
            "created_at": ds["created_at"],
            "updated_at": ds["updated_at"]
        }

    @staticmethod
    def get_preview(dataset_id: str, limit: int = 20) -> Dict[str, Any]:
        ds = DatasetModel.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")
        
        file_path = Path(ds["file_path"])
        df = pd.read_csv(file_path, nrows=limit)
        # Convert NaN to None for JSON compliance
        df = df.replace({np.nan: None})
        rows = df.to_dict(orient="records")
        
        return {
            "id": ds["id"],
            "name": ds["name"],
            "total_rows": ds["row_count"],
            "columns": list(df.columns),
            "rows": rows
        }

    @staticmethod
    def update_config(dataset_id: str, text_col: str, target_col: str, task_type: str = "text_classification", label_mapping: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        updates = {
            "text_column": text_col,
            "target_column": target_col,
            "task_type": task_type
        }
        if label_mapping:
            updates["label_mapping"] = label_mapping
        return DatasetModel.update(dataset_id, updates)
