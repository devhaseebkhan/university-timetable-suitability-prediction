
"""Unified multi-metric evaluation for AIC380 Lab 4."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def calculate_comprehensive_metrics(
    y_true,
    probabilities,
    threshold=0.5
):
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    probabilities = np.asarray(probabilities).astype(float).reshape(-1)

    if len(y_true) != len(probabilities):
        raise ValueError("Target and probability lengths differ.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain NaN or infinity.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_true, predictions,
                average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, predictions,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, predictions,
                average="macro", zero_division=0
            )
        ),
        "unsuitable_precision": float(
            precision_score(
                y_true, predictions,
                pos_label=0, zero_division=0
            )
        ),
        "unsuitable_recall": float(
            recall_score(
                y_true, predictions,
                pos_label=0, zero_division=0
            )
        ),
        "unsuitable_f1": float(
            f1_score(
                y_true, predictions,
                pos_label=0, zero_division=0
            )
        ),
        "suitable_precision": float(
            precision_score(
                y_true, predictions,
                pos_label=1, zero_division=0
            )
        ),
        "suitable_recall": float(
            recall_score(
                y_true, predictions,
                pos_label=1, zero_division=0
            )
        ),
        "suitable_f1": float(
            f1_score(
                y_true, predictions,
                pos_label=1, zero_division=0
            )
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist()
    }
