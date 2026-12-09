import json
from typing import Optional, Dict, Any, List
from datetime import datetime
from app.database.session import get_db

class DatasetModel:
    @staticmethod
    def create(dataset_dict: Dict[str, Any]) -> Dict[str, Any]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO datasets (
                    id, name, filename, file_path, file_size_bytes, row_count,
                    columns_json, text_column, target_column, task_type,
                    label_mapping_json, is_cleaned, cleaning_history_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                dataset_dict["id"],
                dataset_dict["name"],
                dataset_dict["filename"],
                str(dataset_dict["file_path"]),
                dataset_dict.get("file_size_bytes", 0),
                dataset_dict.get("row_count", 0),
                json.dumps(dataset_dict.get("columns", [])),
                dataset_dict.get("text_column"),
                dataset_dict.get("target_column"),
                dataset_dict.get("task_type", "text_classification"),
                json.dumps(dataset_dict.get("label_mapping", {})),
                1 if dataset_dict.get("is_cleaned") else 0,
                json.dumps(dataset_dict.get("cleaning_history", []))
            ))
        return DatasetModel.get_by_id(dataset_dict["id"])

    @staticmethod
    def get_by_id(dataset_id: str) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
            row = cursor.fetchone()
            if not row:
                return None
            row["columns"] = json.loads(row["columns_json"]) if row.get("columns_json") else []
            row["label_mapping"] = json.loads(row["label_mapping_json"]) if row.get("label_mapping_json") else {}
            row["cleaning_history"] = json.loads(row["cleaning_history_json"]) if row.get("cleaning_history_json") else []
            return row

    @staticmethod
    def list_all() -> List[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM datasets ORDER BY created_at DESC")
            rows = cursor.fetchall()
            for row in rows:
                row["columns"] = json.loads(row["columns_json"]) if row.get("columns_json") else []
                row["label_mapping"] = json.loads(row["label_mapping_json"]) if row.get("label_mapping_json") else {}
                row["cleaning_history"] = json.loads(row["cleaning_history_json"]) if row.get("cleaning_history_json") else []
            return rows

    @staticmethod
    def update(dataset_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            set_clauses = []
            values = []
            for k, v in updates.items():
                if k in ("columns", "label_mapping", "cleaning_history"):
                    set_clauses.append(f"{k}_json = ?")
                    values.append(json.dumps(v))
                elif k == "is_cleaned":
                    set_clauses.append("is_cleaned = ?")
                    values.append(1 if v else 0)
                else:
                    set_clauses.append(f"{k} = ?")
                    values.append(str(v) if isinstance(v, (str, int, float)) else v)
            set_clauses.append("updated_at = CURRENT_TIMESTAMP")
            values.append(dataset_id)
            query = f"UPDATE datasets SET {', '.join(set_clauses)} WHERE id = ?"
            cursor.execute(query, tuple(values))
        return DatasetModel.get_by_id(dataset_id)

    @staticmethod
    def delete(dataset_id: str) -> bool:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return cursor.rowcount > 0


class SplitModel:
    @staticmethod
    def create(split_dict: Dict[str, Any]) -> Dict[str, Any]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO dataset_splits (
                    id, dataset_id, train_ratio, val_ratio, test_ratio,
                    train_count, val_count, test_count, random_seed, stratified,
                    split_files_json, class_distribution_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                split_dict["id"],
                split_dict["dataset_id"],
                split_dict["train_ratio"],
                split_dict["val_ratio"],
                split_dict["test_ratio"],
                split_dict["train_count"],
                split_dict["val_count"],
                split_dict["test_count"],
                split_dict["random_seed"],
                1 if split_dict.get("stratified", True) else 0,
                json.dumps(split_dict["split_files"]),
                json.dumps(split_dict.get("class_distribution", {}))
            ))
        return SplitModel.get_by_id(split_dict["id"])

    @staticmethod
    def get_by_id(split_id: str) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM dataset_splits WHERE id = ?", (split_id,))
            row = cursor.fetchone()
            if not row:
                return None
            row["split_files"] = json.loads(row["split_files_json"]) if row.get("split_files_json") else {}
            row["class_distribution"] = json.loads(row["class_distribution_json"]) if row.get("class_distribution_json") else {}
            return row

    @staticmethod
    def get_by_dataset(dataset_id: str) -> List[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM dataset_splits WHERE dataset_id = ? ORDER BY created_at DESC", (dataset_id,))
            rows = cursor.fetchall()
            for r in rows:
                r["split_files"] = json.loads(r["split_files_json"]) if r.get("split_files_json") else {}
                r["class_distribution"] = json.loads(r["class_distribution_json"]) if r.get("class_distribution_json") else {}
            return rows


class ExperimentModel:
    @staticmethod
    def create(exp_dict: Dict[str, Any]) -> Dict[str, Any]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO experiments (
                    id, name, base_model, method, dataset_id, split_id,
                    train_sample_size, hyperparameters_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                exp_dict["id"],
                exp_dict["name"],
                exp_dict["base_model"],
                exp_dict["method"],
                exp_dict["dataset_id"],
                exp_dict["split_id"],
                exp_dict.get("train_sample_size"),
                json.dumps(exp_dict.get("hyperparameters", {})),
                exp_dict.get("status", "queued")
            ))
        return ExperimentModel.get_by_id(exp_dict["id"])

    @staticmethod
    def get_by_id(exp_id: str) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,))
            row = cursor.fetchone()
            if not row:
                return None
            row["hyperparameters"] = json.loads(row["hyperparameters_json"]) if row.get("hyperparameters_json") else {}
            row["epoch_metrics"] = json.loads(row["epoch_metrics_json"]) if row.get("epoch_metrics_json") else []
            row["test_metrics"] = json.loads(row["test_metrics_json"]) if row.get("test_metrics_json") else {}
            return row

    @staticmethod
    def list_all() -> List[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM experiments ORDER BY created_at DESC")
            rows = cursor.fetchall()
            for r in rows:
                r["hyperparameters"] = json.loads(r["hyperparameters_json"]) if r.get("hyperparameters_json") else {}
                r["epoch_metrics"] = json.loads(r["epoch_metrics_json"]) if r.get("epoch_metrics_json") else []
                r["test_metrics"] = json.loads(r["test_metrics_json"]) if r.get("test_metrics_json") else {}
            return rows

    @staticmethod
    def update(exp_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            set_clauses = []
            values = []
            for k, v in updates.items():
                if k in ("hyperparameters", "epoch_metrics", "test_metrics"):
                    set_clauses.append(f"{k}_json = ?")
                    values.append(json.dumps(v))
                else:
                    set_clauses.append(f"{k} = ?")
                    values.append(v)
            set_clauses.append("updated_at = CURRENT_TIMESTAMP")
            values.append(exp_id)
            query = f"UPDATE experiments SET {', '.join(set_clauses)} WHERE id = ?"
            cursor.execute(query, tuple(values))
        return ExperimentModel.get_by_id(exp_id)


class TrainingJobModel:
    @staticmethod
    def create(job_dict: Dict[str, Any]) -> Dict[str, Any]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO training_jobs (
                    id, experiment_id, status, current_epoch, total_epochs,
                    current_step, total_steps, current_loss, current_val_f1,
                    progress_percent, logs
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                job_dict["id"],
                job_dict["experiment_id"],
                job_dict.get("status", "queued"),
                job_dict.get("current_epoch", 0),
                job_dict.get("total_epochs", 0),
                job_dict.get("current_step", 0),
                job_dict.get("total_steps", 0),
                job_dict.get("current_loss"),
                job_dict.get("current_val_f1"),
                job_dict.get("progress_percent", 0.0),
                job_dict.get("logs", "")
            ))
        return TrainingJobModel.get_by_id(job_dict["id"])

    @staticmethod
    def get_by_id(job_id: str) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,))
            return cursor.fetchone()

    @staticmethod
    def get_by_experiment(experiment_id: str) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM training_jobs WHERE experiment_id = ? ORDER BY created_at DESC LIMIT 1", (experiment_id,))
            return cursor.fetchone()

    @staticmethod
    def update(job_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with get_db() as conn:
            cursor = conn.cursor()
            set_clauses = []
            values = []
            for k, v in updates.items():
                set_clauses.append(f"{k} = ?")
                values.append(v)
            set_clauses.append("updated_at = CURRENT_TIMESTAMP")
            values.append(job_id)
            query = f"UPDATE training_jobs SET {', '.join(set_clauses)} WHERE id = ?"
            cursor.execute(query, tuple(values))
        return TrainingJobModel.get_by_id(job_id)

    @staticmethod
    def append_log(job_id: str, log_line: str):
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT logs FROM training_jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            current = row["logs"] or "" if row else ""
            new_logs = (current + "\n" + log_line).strip()
            cursor.execute("UPDATE training_jobs SET logs = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?", (new_logs, job_id))
