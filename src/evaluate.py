"""
Model evaluation, metrics computation, validation threshold optimization,
and error analysis utilities.
Stale TF-IDF-specific logic (get_top_features) removed — this module is
purely SBERT + metadata focused.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None
) -> Dict[str, Any]:
    """
    Compute metrics for binary spam classification (spam=1, ham=0).
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    roc_auc = roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan
    pr_auc = average_precision_score(y_true, y_proba) if y_proba is not None else np.nan

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / max(1, (fp + tn))
    fnr = fn / max(1, (fn + tp))

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if not np.isnan(roc_auc) else None,
        "pr_auc": float(pr_auc) if not np.isnan(pr_auc) else None,
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def find_optimal_threshold(y_val: np.ndarray, y_val_proba: np.ndarray) -> Dict[str, Any]:
    """
    Find optimal classification probability threshold on validation set.
    Uses a composite score that heavily penalizes FPR (3×) to strongly
    prioritize legitimate email recall while maintaining strong spam detection.
    """
    best_threshold = 0.50
    best_score = -1.0
    best_metrics = None

    thresholds = np.linspace(0.35, 0.80, 46)

    for thresh in thresholds:
        y_pred = (y_val_proba >= thresh).astype(int)
        metrics = compute_metrics(y_val, y_pred, y_val_proba)

        # Heavy FPR penalty (3×) to minimize false positives on legitimate emails
        score = metrics["f1"] - (metrics["false_positive_rate"] * 3.0)
        if score > best_score:
            best_score = score
            best_threshold = float(thresh)
            best_metrics = metrics

    return {
        "optimal_threshold": float(best_threshold),
        "val_metrics": best_metrics
    }


def perform_error_analysis(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract False Positives (HAM predicted as SPAM) and False Negatives (SPAM predicted as HAM).
    """
    df_analysis = df_test.copy()
    df_analysis["actual"] = y_true
    df_analysis["predicted"] = y_pred
    if y_proba is not None:
        df_analysis["spam_probability"] = y_proba

    fp = df_analysis[(df_analysis["actual"] == 0) & (df_analysis["predicted"] == 1)].copy()
    fn = df_analysis[(df_analysis["actual"] == 1) & (df_analysis["predicted"] == 0)].copy()

    return fp, fn
