import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, mean_squared_error, mean_absolute_error,
)
from typing import Dict


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse  = float(mean_squared_error(y_true, y_pred))
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    ss_r = np.sum((y_true - y_pred) ** 2)
    ss_t = np.sum((y_true - y_true.mean()) ** 2)
    r2   = float(1 - ss_r / ss_t) if ss_t > 0 else 0.0
    return {"MSE": round(mse, 4), "MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                            y_prob: np.ndarray = None) -> Dict[str, float]:
    metrics = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_score":  round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro"
            )), 4)
        except Exception:
            pass
    return metrics
