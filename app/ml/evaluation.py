"""Model evaluation metrics.

Every number returned here is computed from real predictions against real
labels — the UI never invents a metric.  ROC / PR curves are downsampled to a
bounded number of points so the JSON payload (and the SVG that renders it) stays
small.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

MAX_CURVE_POINTS = 60


def curve_points(x_values, y_values, *, max_points: int = MAX_CURVE_POINTS) -> dict:
    """Downsample a curve to at most ``max_points`` points."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.size == 0:
        return {"x": [], "y": []}
    if x.size > max_points:
        positions = np.linspace(0, x.size - 1, max_points).round().astype(int)
        positions = np.unique(positions)
        x, y = x[positions], y[positions]
    return {"x": [round(float(value), 6) for value in x], "y": [round(float(value), 6) for value in y]}


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Return the full metric bundle for a binary (illicit vs licit) task."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = None if y_score is None else np.asarray(y_score, dtype=float)

    metrics: dict = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "support": {
            "illicit": int(np.sum(y_true == 1)),
            "licit": int(np.sum(y_true == 0)),
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["licit", "illicit"],
            zero_division=0,
            output_dict=True,
        ),
    }

    both_classes = np.unique(y_true).size == 2
    if y_score is not None and both_classes:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 6)
        metrics["average_precision"] = round(float(average_precision_score(y_true, y_score)), 6)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        metrics["roc_curve"] = curve_points(fpr, tpr)
        metrics["pr_curve"] = _pr_curve(y_true, y_score)
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None
        metrics["roc_curve"] = {"x": [], "y": []}
        metrics["pr_curve"] = {"x": [], "y": []}

    return metrics


def _pr_curve(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    # ``precision_recall_curve`` returns recall descending; sort ascending so the
    # plot reads left-to-right.
    order = np.argsort(recall)
    return curve_points(recall[order], precision[order])
