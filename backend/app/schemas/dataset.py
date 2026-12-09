from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Union

class ColumnInfo(BaseModel):
    name: str
    dtype: str
    missing_count: int
    missing_percentage: float
    unique_count: int
    sample_values: List[Any] = []

class DatasetSummary(BaseModel):
    id: str
    name: str
    filename: str
    file_size_bytes: int
    file_size_mb: float
    row_count: int
    columns: List[str]
    column_details: List[ColumnInfo]
    text_column: Optional[str] = None
    target_column: Optional[str] = None
    task_type: Optional[str] = "text_classification"
    label_distribution: Dict[str, int] = {}
    is_cleaned: bool = False
    cleaning_history: List[Dict[str, Any]] = []
    created_at: str
    updated_at: str

class DatasetPreview(BaseModel):
    id: str
    name: str
    total_rows: int
    columns: List[str]
    rows: List[Dict[str, Any]]

class CleanStepOptions(BaseModel):
    # Step 3: Missing values
    handle_missing: bool = True
    missing_strategy: str = "drop" # "drop" or "fill_unknown"
    
    # Step 4: Duplicates
    handle_duplicates: bool = True
    duplicate_subset: str = "text_only" # "all_columns" or "text_only"
    
    # Step 5: Text outliers
    handle_outliers: bool = True
    min_char_length: int = 5
    max_char_length: int = 4000
    remove_outliers: bool = False # Flag or remove
    
    # Step 6: Text preprocessing
    normalize_whitespace: bool = True
    remove_html: bool = True
    lowercase: bool = False # Usually lowercase is optional or handled by tokenizer
    remove_urls: bool = True
    preserve_punctuation: bool = True # Crucial for NLP syntax and sentiment
    
    # Step 7: Categorical encoding (labels)
    encode_labels: bool = True
    
    # Text and target column selection
    text_column: str
    target_column: str

class CleaningResult(BaseModel):
    dataset_id: str
    cleaned_dataset_id: str
    original_row_count: int
    cleaned_row_count: int
    rows_removed: int
    missing_removed: int
    duplicates_removed: int
    outliers_flagged: int
    label_mapping: Dict[str, int]
    cleaning_log: List[str]
    summary_stats: Dict[str, Any]

class SplitRequest(BaseModel):
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    stratified: bool = True
    small_data_subset_size: Optional[int] = None # e.g. 50, 100, 250, 500

class SplitResult(BaseModel):
    split_id: str
    dataset_id: str
    train_count: int
    val_count: int
    test_count: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_seed: int
    stratified: bool
    class_distribution: Dict[str, Dict[str, int]]
    created_at: str
