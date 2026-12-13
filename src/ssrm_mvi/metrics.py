"""MVI scoring and the original OOF threshold rule."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.nan_to_num(np.asarray(y_prob).astype(float), nan=0.5, posinf=1.0, neginf=0.0)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_prob))
    except ValueError:
        return float("nan")

def compute_metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sen = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spe = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "auc": float("nan") if y_prob is None else safe_auc(y_true, y_prob),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": sen,
        "specificity": spe,
        "bal_acc": 0.5 * (sen + spe),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

def compute_metrics_from_prob(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_prob = np.nan_to_num(np.asarray(y_prob).astype(float), nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (y_prob >= float(threshold)).astype(np.int64)
    return compute_metrics_from_pred(y_true, y_pred, y_prob)

def find_best_stable_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, Dict[str, float]]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.nan_to_num(np.asarray(y_prob).astype(float), nan=0.5), 1e-6, 1.0 - 1e-6)
    candidate_thresholds = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), y_prob]))
    best_thr, best_key, best_metrics = 0.5, None, None
    for thr in candidate_thresholds:
        metrics = compute_metrics_from_prob(y_true, y_prob, float(thr))
        key = (round(metrics["bal_acc"], 8), round(metrics["f1"], 8), round(metrics["sensitivity"], 8), -abs(float(thr) - 0.5))
        if best_key is None or key > best_key:
            best_key, best_thr, best_metrics = key, float(thr), metrics
    best_metrics["threshold"] = best_thr
    return best_thr, best_metrics
