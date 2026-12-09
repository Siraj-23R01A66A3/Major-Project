import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from app.core.config import settings
from app.core.logging import logger
from app.database.models import ExperimentModel, DatasetModel, SplitModel

class ReportService:
    @staticmethod
    def generate_experiment_report(experiment_id: str) -> Dict[str, Any]:
        """Generates comprehensive academic evaluation report and markdown artifact."""
        exp = ExperimentModel.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")

        ds = DatasetModel.get_by_id(exp["dataset_id"])
        split = SplitModel.get_by_id(exp["split_id"])
        test_metrics = exp.get("test_metrics") or {}

        # 1. Generate Confusion Matrix plot if metrics exist
        cm_image_path = None
        if "confusion_matrix" in test_metrics:
            cm_data = test_metrics["confusion_matrix"]
            labels = cm_data.get("labels", [])
            matrix = np.array(cm_data.get("matrix", []))
            
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(matrix, interpolation='nearest', cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)
            ax.set(
                xticks=np.arange(len(labels)),
                yticks=np.arange(len(labels)),
                xticklabels=labels,
                yticklabels=labels,
                title=f"Confusion Matrix: {exp['name']}",
                ylabel='True label',
                xlabel='Predicted label'
            )
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

            # Annotate cells
            thresh = matrix.max() / 2. if matrix.max() > 0 else 1
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, format(matrix[i, j], 'd'),
                            ha="center", va="center",
                            color="white" if matrix[i, j] > thresh else "black")
            fig.tight_layout()
            
            cm_filename = f"confusion_matrix_{experiment_id[:8]}.png"
            cm_file = settings.REPORTS_DIR / cm_filename
            fig.savefig(str(cm_file), dpi=200)
            plt.close(fig)
            cm_image_path = str(cm_file)

        # 2. Generate Markdown Academic Report
        hp = exp.get("hyperparameters", {})
        epoch_history = exp.get("epoch_metrics", [])
        
        report_md = f"""# ACADEMIC RESEARCH REPORT
## Parameter-Efficient Transfer Learning for Text Intelligence
### Adapting Foundation Models with Minimal Data

**Experiment Name:** {exp['name']}  
**Date:** {exp['created_at']}  
**Status:** {exp['status'].upper()}  

---

### 1. Executive Summary & Objective
The objective of this research is to evaluate Parameter-Efficient Transfer Learning (PETL) techniques for adapting foundation language models to text classification tasks under minimal-data constraints. By freezing the vast majority of foundation model weights and tuning either low-rank adapter matrices (LoRA) or task-specific classification heads, we evaluate the trade-off between computational efficiency (trainable parameters, memory footprint, training duration) and generalization performance (Macro F1-Score, Accuracy).

---

### 2. Dataset & Preprocessing Protocol
- **Dataset:** {ds['name'] if ds else 'N/A'} ({ds['filename'] if ds else 'N/A'})
- **Task Type:** {ds.get('task_type', 'text_classification') if ds else 'N/A'}
- **Original Records:** {ds.get('row_count', 'N/A') if ds else 'N/A'}
- **Label Mapping:** `{json.dumps(ds.get('label_mapping', {}) if ds else {})}`
- **Cleaning Protocol (Reference Image 1):**
  - Text whitespace & unicode normalization applied
  - Duplicate text detection and elimination
  - Punctuation & semantic syntax preserved for transformer tokenization
  - Outlier text length inspection

---

### 3. Data Splitting & Experimental Controls (Reference Image 2)
- **Train Split:** {split.get('train_count', 'N/A')} examples ({split.get('train_ratio', 0.7)*100:.0f}%)
- **Validation Split:** {split.get('val_count', 'N/A')} examples ({split.get('val_ratio', 0.15)*100:.0f}%)
- **Test Split (Held-Out):** {split.get('test_count', 'N/A')} examples ({split.get('test_ratio', 0.15)*100:.0f}%)
- **Random Seed:** {split.get('random_seed', 42)} (Stratified)
- **Few-Shot Training Sample Size:** {exp.get('train_sample_size') if exp.get('train_sample_size') else 'Full Available Training Set'}

---

### 4. Model Architecture & Adaptation Technique
- **Foundation Model:** `{exp['base_model']}`
- **Adaptation Method:** `{exp['method'].upper()}`
- **Trainable Parameters:** {f"{exp['trainable_params']:,}" if exp.get('trainable_params') else 'N/A'}
- **Total Model Parameters:** {f"{exp['total_params']:,}" if exp.get('total_params') else 'N/A'}
- **Parameter Efficiency:** `{exp.get('trainable_percentage', 'N/A')}%` of model weights trained
- **Hyperparameters:**
  - Learning Rate: `{hp.get('learning_rate')}`
  - Epochs: `{hp.get('epochs')}`
  - Batch Size: `{hp.get('batch_size')}`
  - LoRA Rank (r): `{hp.get('lora_r', 'N/A')}`
  - LoRA Alpha: `{hp.get('lora_alpha', 'N/A')}`
  - LoRA Dropout: `{hp.get('lora_dropout', 'N/A')}`

---

### 5. Empirical Results & Performance Metrics

#### Validation Convergence History
| Epoch | Training Loss | Validation Loss | Validation Accuracy | Validation Macro F1 | Duration (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
"""
        for ep in epoch_history:
            report_md += f"| {ep.get('epoch')} | {ep.get('train_loss')} | {ep.get('val_loss')} | {ep.get('val_accuracy')} | {ep.get('val_macro_f1')} | {ep.get('duration_seconds')}s |\n"

        report_md += f"""
#### Held-Out Test Set Performance (Unbiased Final Evaluation)
- **Accuracy:** `{exp.get('test_accuracy', 'Not evaluated')}`
- **Macro F1-Score:** `{exp.get('test_macro_f1', 'Not evaluated')}`
- **Weighted F1-Score:** `{exp.get('test_weighted_f1', 'Not evaluated')}`
- **Total Training Duration:** `{exp.get('training_duration_seconds', 'N/A')} seconds`
- **Peak VRAM / Memory:** `{exp.get('peak_memory_mb', 'N/A')} MB`

"""
        if "per_class" in test_metrics:
            report_md += "#### Per-Class Performance Breakdown\n| Class | Precision | Recall | F1-Score | Support |\n| :--- | :---: | :---: | :---: | :---: |\n"
            for c_name, scores in test_metrics["per_class"].items():
                report_md += f"| {c_name} | {scores.get('precision')} | {scores.get('recall')} | {scores.get('f1')} | {scores.get('support')} |\n"

        report_md += """
---

### 6. Key Insights & Academic Conclusion
1. **Parameter Efficiency:** LoRA enables adaptation of the transformer architecture while updating only a tiny fraction (<1%) of the total parameter count, substantially mitigating memory requirements.
2. **Minimal Data Adaptation:** When training on constrained samples, parameter-efficient adapters mitigate catastrophic forgetting and catastrophic overfitting compared to unconstrained full fine-tuning.
3. **Inference Readiness:** The trained adapter weights are modular and can be dynamically swapped onto the foundation model at inference time.
"""
        report_filename = f"academic_report_{experiment_id[:8]}.md"
        report_file = settings.REPORTS_DIR / report_filename
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_md)

        ExperimentModel.update(experiment_id, {"report_path": str(report_file)})

        return {
            "experiment_id": experiment_id,
            "report_path": str(report_file),
            "report_markdown": report_md,
            "confusion_matrix_image": cm_image_path
        }
