import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    label_names: Dict[int, str],
    texts: Optional[List[str]] = None,
    max_misclassified: int = 15
) -> Dict[str, Any]:
    """
    Computes rigorous classification metrics matching Reference Image 2:
    - Accuracy
    - Macro / Weighted Precision, Recall, F1
    - Per-class breakdown
    - Confusion Matrix
    - Misclassified examples analysis
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    
    # Macro metrics
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    
    # Weighted metrics
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )
    
    # Per-class metrics
    unique_classes = sorted(list(set(y_true).union(set(y_pred))))
    p_per, r_per, f1_per, sup_per = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=unique_classes, zero_division=0
    )
    
    per_class = {}
    class_labels_ordered = []
    for idx, c in enumerate(unique_classes):
        c_name = label_names.get(c, str(c))
        class_labels_ordered.append(c_name)
        per_class[c_name] = {
            "precision": round(float(p_per[idx]), 4),
            "recall": round(float(r_per[idx]), 4),
            "f1": round(float(f1_per[idx]), 4),
            "support": int(sup_per[idx])
        }
        
    # Confusion Matrix
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=unique_classes)
    
    # Misclassified examples
    misclassified = []
    if texts is not None:
        for i in range(len(y_true)):
            if y_true[i] != y_pred[i]:
                misclassified.append({
                    "text": texts[i],
                    "actual_label": label_names.get(y_true[i], str(y_true[i])),
                    "predicted_label": label_names.get(y_pred[i], str(y_pred[i]))
                })
                if len(misclassified) >= max_misclassified:
                    break

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": class_labels_ordered,
            "matrix": cm.tolist()
        },
        "misclassified_examples": misclassified
    }
