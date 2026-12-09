import uuid
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from sklearn.model_selection import train_test_split

from app.core.config import settings
from app.core.logging import logger
from app.database.models import DatasetModel, SplitModel
from app.schemas.dataset import SplitRequest

class SplittingService:
    @staticmethod
    def create_split(dataset_id: str, request: SplitRequest) -> Dict[str, Any]:
        """
        Implements reproducible stratified train/validation/test splitting
        following Reference Image 2 (70% Train, 15% Val, 15% Test).
        """
        # Validate ratios
        total_ratio = request.train_ratio + request.val_ratio + request.test_ratio
        if not np.isclose(total_ratio, 1.0, atol=1e-3):
            raise ValueError(f"Split proportions must sum to 1.0 (current sum: {total_ratio:.3f})")

        ds = DatasetModel.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")

        file_path = Path(ds["file_path"])
        df = pd.read_csv(file_path)

        text_col = ds.get("text_column") or "text"
        target_col = "encoded_label" if "encoded_label" in df.columns else ds.get("target_column")

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")

        # Stratified split requires class balance
        stratify_col = df[target_col] if request.stratified else None

        # First split: Train vs Temp (Val + Test)
        temp_ratio = request.val_ratio + request.test_ratio
        train_df, temp_df = train_test_split(
            df,
            test_size=temp_ratio,
            random_state=request.random_seed,
            stratify=stratify_col,
            shuffle=True
        )

        # Second split: Val vs Test
        val_relative_ratio = request.val_ratio / temp_ratio
        temp_stratify = temp_df[target_col] if request.stratified else None
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1.0 - val_relative_ratio),
            random_state=request.random_seed,
            stratify=temp_stratify,
            shuffle=True
        )

        # Check for data leakage
        if text_col in train_df.columns:
            train_texts = set(train_df[text_col].dropna().astype(str))
            test_leaks = test_df[test_df[text_col].astype(str).isin(train_texts)]
            if len(test_leaks) > 0:
                logger.warning(f"Detected {len(test_leaks)} identical text overlap between train and test. Removing from test.")
                test_df = test_df[~test_df[text_col].astype(str).isin(train_texts)]

        # Small data subset sampling if specified
        if request.small_data_subset_size and request.small_data_subset_size < len(train_df):
            # Stratified sample for few-shot transfer learning
            sub_stratify = train_df[target_col] if request.stratified else None
            train_df, _ = train_test_split(
                train_df,
                train_size=request.small_data_subset_size,
                random_state=request.random_seed,
                stratify=sub_stratify,
                shuffle=True
            )

        split_id = str(uuid.uuid4())
        split_dir = settings.SPLITS_DIR / split_id
        split_dir.mkdir(parents=True, exist_ok=True)

        train_path = split_dir / "train.csv"
        val_path = split_dir / "val.csv"
        test_path = split_dir / "test.csv"

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        # Class distribution per split
        class_distribution = {
            "train": {str(k): int(v) for k, v in train_df[target_col].value_counts().to_dict().items()},
            "val": {str(k): int(v) for k, v in val_df[target_col].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in test_df[target_col].value_counts().to_dict().items()}
        }

        split_record = {
            "id": split_id,
            "dataset_id": dataset_id,
            "train_ratio": request.train_ratio,
            "val_ratio": request.val_ratio,
            "test_ratio": request.test_ratio,
            "train_count": len(train_df),
            "val_count": len(val_df),
            "test_count": len(test_df),
            "random_seed": request.random_seed,
            "stratified": request.stratified,
            "split_files": {
                "train": str(train_path),
                "val": str(val_path),
                "test": str(test_path)
            },
            "class_distribution": class_distribution
        }

        saved_split = SplitModel.create(split_record)
        return saved_split
