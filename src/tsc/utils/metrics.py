# src/tsc/utils/metrics.py

import numpy as np


def accuracy(y_pred, y_true):
    """Compute accuracy of predictions."""
    return np.mean(y_true == y_pred)


def precision(y_pred, y_true):
    """Compute precision of predictions (positive class == 1)."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true != 1) & (y_pred == 1))
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall(y_pred, y_true):
    """Compute recall of predictions (positive class == 1)."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred != 1))
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def f1_score(y_pred, y_true):
    """Compute F1 score of predictions."""
    prec = precision(y_pred, y_true)
    rec = recall(y_pred, y_true)
    if prec + rec == 0:
        return 0.0
    return 2 * (prec * rec) / (prec + rec)


def best_threshold(y_pred, y_true):
    """Find optimal threshold on continuous predictions that maximize F1."""

    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if y_pred.size == 0:
        return 0.0

    # Use finite predictions only as candidates
    finite_mask = np.isfinite(y_pred)
    if not np.any(finite_mask):
        return 0.0
    finite_preds = y_pred[finite_mask]

    # Use unique finite predictions only as candidates (or quantiles if too many)
    unique_preds = np.unique(finite_preds)
    if unique_preds.size > 200:
        candidates = np.unique(np.quantile(finite_preds, np.linspace(0.01, 0.99, 200)))
    else:
        candidates = unique_preds

    best_threshold, best_f1 = float(candidates[0]), -1.0
    for threshold in candidates:
        # Convert the continuous predictions into binary values
        y_classes = np.where(y_pred >= threshold, 1, -1)

        # Compute the f1 score for this binary prediction
        current_f1 = f1_score(y_classes, y_true)

        # Keep threshold that gives best f1 (or smallest if tie)
        if (current_f1 > best_f1) or (
            current_f1 == best_f1 and threshold < best_threshold
        ):
            best_f1 = current_f1
            best_threshold = float(threshold)
    return best_threshold
