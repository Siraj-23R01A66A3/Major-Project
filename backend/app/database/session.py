import sqlite3
from pathlib import Path
from contextlib import contextmanager
from app.core.config import settings
from app.core.logging import logger

def dict_factory(cursor, row):
    d = {}
    for idx, col in enumerate(cursor.description):
        d[col[0]] = row[idx]
    return d

@contextmanager
def get_db():
    conn = sqlite3.connect(str(settings.DB_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = dict_factory
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.error(f"Database transaction error: {e}")
        raise
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Datasets table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size_bytes INTEGER,
            row_count INTEGER,
            columns_json TEXT,
            text_column TEXT,
            target_column TEXT,
            task_type TEXT,
            label_mapping_json TEXT,
            is_cleaned INTEGER DEFAULT 0,
            cleaning_history_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)
        
        # Splits table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS dataset_splits (
            id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            train_ratio REAL NOT NULL,
            val_ratio REAL NOT NULL,
            test_ratio REAL NOT NULL,
            train_count INTEGER NOT NULL,
            val_count INTEGER NOT NULL,
            test_count INTEGER NOT NULL,
            random_seed INTEGER NOT NULL,
            stratified INTEGER DEFAULT 1,
            split_files_json TEXT NOT NULL,
            class_distribution_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id)
        );
        """)
        
        # Experiments table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            base_model TEXT NOT NULL,
            method TEXT NOT NULL, -- 'lora', 'head_tuning', 'full_finetune'
            dataset_id TEXT NOT NULL,
            split_id TEXT NOT NULL,
            train_sample_size INTEGER, -- e.g. 50, 100, 250, 500, or full
            hyperparameters_json TEXT NOT NULL,
            trainable_params INTEGER,
            total_params INTEGER,
            trainable_percentage REAL,
            training_duration_seconds REAL,
            peak_memory_mb REAL,
            status TEXT NOT NULL, -- 'queued', 'training', 'completed', 'failed', 'cancelled'
            epoch_metrics_json TEXT,
            validation_accuracy REAL,
            validation_macro_f1 REAL,
            test_accuracy REAL,
            test_macro_f1 REAL,
            test_weighted_f1 REAL,
            test_metrics_json TEXT,
            adapter_path TEXT,
            report_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id),
            FOREIGN KEY (split_id) REFERENCES dataset_splits(id)
        );
        """)
        
        # Training Jobs table for async tracking
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_jobs (
            id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            status TEXT NOT NULL, -- 'queued', 'preparing_data', 'loading_model', 'training', 'validating', 'saving_model', 'completed', 'failed', 'cancelled'
            current_epoch INTEGER DEFAULT 0,
            total_epochs INTEGER DEFAULT 0,
            current_step INTEGER DEFAULT 0,
            total_steps INTEGER DEFAULT 0,
            current_loss REAL,
            current_val_f1 REAL,
            progress_percent REAL DEFAULT 0.0,
            logs TEXT,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        );
        """)
        
        logger.info("Database initialized successfully at %s", settings.DB_PATH)

