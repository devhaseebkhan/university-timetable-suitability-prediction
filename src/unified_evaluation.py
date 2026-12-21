
"""Unified test evaluation for four Lab 3 baselines and Lab 4 model."""

from pathlib import Path
import time
import json
import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from src.models import StandardMLP, ResidualMLP, CNN1D
from src.proposed_model import ProposedTimetableNet
from src.metrics import calculate_comprehensive_metrics


def safe_torch_load(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        return torch.load(path, map_location=device)


def extract_state_dict(payload):
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            return payload["model_state_dict"]
        if "state_dict" in payload:
            return payload["state_dict"]

    return payload


def count_torch_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def predict_torch(model, X, device):
    model.eval()
    results = []

    with torch.inference_mode():
        for row in X:
            tensor = torch.as_tensor(
                row,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            logits = model(tensor)
            probability = torch.sigmoid(logits).item()
            results.append(probability)

    return np.asarray(results, dtype=float)


def predict_tabnet(model, X):
    probabilities = model.predict_proba(
        np.asarray(X, dtype=np.float32)
    )

    return np.asarray(probabilities[:, 1], dtype=float)


def measure_torch_latency(model, X, device, sample_count=200):
    """Median individual forward-pass time, excluding preprocessing."""

    model.eval()
    samples = X[:min(sample_count, len(X))]

    # Warm-up
    with torch.inference_mode():
        for row in samples[:min(10, len(samples))]:
            tensor = torch.as_tensor(
                row, dtype=torch.float32, device=device
            ).unsqueeze(0)
            model(tensor)

        timings = []

        for row in samples:
            tensor = torch.as_tensor(
                row, dtype=torch.float32, device=device
            ).unsqueeze(0)

            start = time.perf_counter()

            model(tensor)

            elapsed = time.perf_counter() - start
            timings.append(elapsed * 1000)

    return float(np.median(timings)), float(np.mean(timings))


def measure_tabnet_latency(model, X, sample_count=200):
    samples = X[:min(sample_count, len(X))]

    for row in samples[:min(10, len(samples))]:
        model.predict_proba(row.reshape(1, -1))

    timings = []

    for row in samples:
        start = time.perf_counter()
        model.predict_proba(row.reshape(1, -1))
        timings.append((time.perf_counter() - start) * 1000)

    return float(np.median(timings)), float(np.mean(timings))



def load_candidate_metadata(root, feature_names, X, y):
    """Load and verify the engineered candidate CSV."""

    csv_path = root / "datasets/combined_candidates_engineered.csv"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    frame = pd.read_csv(csv_path)

    if len(frame) != len(y):
        raise ValueError("Candidate row count does not match feature matrix.")

    missing = [
        name for name in feature_names if name not in frame.columns
    ]

    if missing:
        raise ValueError(f"Missing engineered features: {missing}")

    candidate_X = frame[feature_names].to_numpy(dtype=np.float32)

    if not np.allclose(candidate_X, X, rtol=1e-5, atol=1e-6):
        raise ValueError("Engineered features do not match feature matrix.")

    if "suitability_label" not in frame.columns:
        raise ValueError("Missing suitability_label column.")

    candidate_y = frame["suitability_label"].to_numpy().astype(int)

    if not np.array_equal(candidate_y, y.astype(int)):
        raise ValueError("Engineered labels do not match feature matrix.")

    frame = frame.copy()
    frame["original_row"] = np.arange(len(frame))

    print("Engineered candidate metadata verified exactly.")
    return frame


def run_unified_evaluation(project_dir, device="cpu"):
    root = Path(project_dir)
    device = torch.device(device)

    if not root.exists():
        raise FileNotFoundError(root)

    # Load exact original feature matrix and locked split.
    matrix = np.load(
        root / "datasets/feature_matrix_v1.npz",
        allow_pickle=False
    )

    split = np.load(
        root / "splits/grouped_split_v1.npz",
        allow_pickle=False
    )

    X = matrix["X"].astype(np.float32)
    y = matrix["y"].astype(int)
    feature_names = matrix["feature_columns"].tolist()

    test_idx = split["test_idx"].astype(int)

    # Apply the original train-fitted scaler.
    import joblib

    scaler = joblib.load(
        root / "preprocessing/standard_scaler.pkl"
    )

    # Preserve the feature names used when fitting the scaler.
    X_frame = pd.DataFrame(X, columns=feature_names)

    X_scaled = scaler.transform(X_frame).astype(np.float32)

    X_test = X_scaled[test_idx]
    y_test = y[test_idx]

    print("=" * 70)
    print("AIC380 LAB 4 - UNIFIED TEST EVALUATION")
    print("=" * 70)
    print("Device:", device)
    print("Test samples:", len(test_idx))
    print("Features:", len(feature_names))
    print("Test label counts:", dict(zip(
        *np.unique(y_test, return_counts=True)
    )))
    print("Test set remains fixed.")

    results_dir = root / "results/lab4"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load baseline models.
    models = {}

    baseline_configs = [
        (
            "Standard MLP",
            StandardMLP(),
            root / "checkpoints/standard_mlp_best.pth"
        ),
        (
            "Residual MLP",
            ResidualMLP(),
            root / "checkpoints/residual_mlp_best.pth"
        ),
        (
            "1D-CNN",
            CNN1D(),
            root / "checkpoints/cnn1d_best.pth"
        )
    ]

    for name, model, checkpoint_path in baseline_configs:
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        payload = safe_torch_load(checkpoint_path, device)
        model.load_state_dict(extract_state_dict(payload))
        models[name] = model.to(device).eval()

    # Load TabNet.
    try:
        from pytorch_tabnet.tab_model import TabNetClassifier
    except ImportError as exc:
        raise ImportError(
            "Install pytorch-tabnet before evaluation."
        ) from exc

    tabnet_path = root / "checkpoints/tabnet_model.zip"

    if not tabnet_path.exists():
        raise FileNotFoundError(tabnet_path)

    tabnet = TabNetClassifier()
    tabnet.load_model(str(tabnet_path))
    models["TabNet"] = tabnet

    # Load selected Assignment 4 model.
    proposed_path = (
        root / "saved_models/proposed/best_model.pt"
    )

    if not proposed_path.exists():
        raise FileNotFoundError(proposed_path)

    proposed_checkpoint = safe_torch_load(
        proposed_path, device
    )

    proposed_config = proposed_checkpoint["model_config"]

    proposed = ProposedTimetableNet(**proposed_config)
    proposed.load_state_dict(
        proposed_checkpoint["model_state_dict"]
    )

    proposed = proposed.to(device).eval()
    models["Proposed (Ours)"] = proposed

    # Candidate metadata for error audit.
    candidate_frame = load_candidate_metadata(
        root, feature_names, X, y
    )

    candidate_test = (
        candidate_frame.iloc[test_idx].reset_index(drop=True)
    )

    candidate_test["true_label"] = y_test

    all_probabilities = {}
    metric_rows = []
    latency_rows = []

    for name, model in models.items():
        print("\nEvaluating:", name)

        if name == "TabNet":
            probabilities = predict_tabnet(model, X_test)

            median_latency, mean_latency = (
                measure_tabnet_latency(model, X_test)
            )

            parameter_count = count_torch_parameters(
                model.network
            )

        else:
            probabilities = predict_torch(
                model, X_test, device
            )

            median_latency, mean_latency = (
                measure_torch_latency(
                    model, X_test, device
                )
            )

            parameter_count = count_torch_parameters(model)

        metrics = calculate_comprehensive_metrics(
            y_test, probabilities
        )

        all_probabilities[name] = probabilities

        row = {
            "category": (
                "Proposed" if name == "Proposed (Ours)"
                else "Baseline"
            ),
            "model": name,
            "parameters": parameter_count,
            "parameters_millions": parameter_count / 1_000_000,
            "latency_ms": median_latency,
            "latency_mean_ms": mean_latency,
            **{
                key: value
                for key, value in metrics.items()
                if key != "confusion_matrix"
            }
        }

        metric_rows.append(row)

        latency_rows.append({
            "model": name,
            "latency_median_ms": median_latency,
            "latency_mean_ms": mean_latency,
            "measurement_batch_size": 1,
            "measurement_samples": min(200, len(X_test)),
            "device": str(device)
        })

        print(
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f} | "
            f"Latency={median_latency:.4f} ms/sample"
        )

    comparison = pd.DataFrame(metric_rows)

    comparison_path = (
        results_dir / "master_comparison.csv"
    )
    comparison.to_csv(comparison_path, index=False)

    pd.DataFrame(latency_rows).to_csv(
        results_dir / "inference_latency.csv",
        index=False
    )

    # Save probabilities and predictions for reproducibility.
    predictions_frame = candidate_test.copy()

    for name, probabilities in all_probabilities.items():
        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )

        predictions_frame[f"{safe_name}_probability"] = probabilities
        predictions_frame[f"{safe_name}_prediction"] = (
            probabilities >= 0.5
        ).astype(int)

    predictions_frame.to_csv(
        results_dir / "test_predictions_all_models.csv",
        index=False
    )

    # Per-instance metrics: LUMS and WBG.
    per_instance_rows = []

    if "instance_id" in candidate_test.columns:
        for instance_id, group in candidate_test.groupby("instance_id"):
            positions = group.index.to_numpy()
            instance_y = y_test[positions]

            for name, probabilities in all_probabilities.items():
                instance_probabilities = probabilities[positions]

                metrics = calculate_comprehensive_metrics(
                    instance_y, instance_probabilities
                )

                per_instance_rows.append({
                    "instance_id": instance_id,
                    "model": name,
                    "samples": len(positions),
                    "suitable_rate": float(instance_y.mean()),
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "unsuitable_f1": metrics["unsuitable_f1"],
                    "suitable_f1": metrics["suitable_f1"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"]
                })

    if per_instance_rows:
        pd.DataFrame(per_instance_rows).to_csv(
            results_dir / "per_instance_test_metrics.csv",
            index=False
        )

    # Confusion matrices for all five models.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for index, (name, probabilities) in enumerate(
        all_probabilities.items()
    ):
        predictions = (probabilities >= 0.5).astype(int)

        cm = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Unsuitable", "Suitable"]
        )

        display.plot(
            ax=axes[index],
            cmap="Blues",
            colorbar=False
        )

        axes[index].set_title(name)

    axes[-1].axis("off")
    fig.suptitle("Test Confusion Matrices")
    fig.tight_layout()

    confusion_path = results_dir / "test_confusion_matrices.png"
    fig.savefig(confusion_path, dpi=200)
    plt.show()
    plt.close(fig)

    # ROC and precision-recall curves.
    from sklearn.metrics import roc_auc_score, average_precision_score

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, probabilities in all_probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        roc_value = roc_auc_score(y_test, probabilities)

        precision, recall, _ = precision_recall_curve(
            y_test, probabilities
        )

        pr_value = average_precision_score(
            y_test, probabilities
        )

        axes[0].plot(
            fpr, tpr,
            label=f"{name} (AUC={roc_value:.3f})"
        )

        axes[1].plot(
            recall, precision,
            label=f"{name} (AP={pr_value:.3f})"
        )

    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    fig.tight_layout()

    curves_path = results_dir / "test_roc_pr_curves.png"
    fig.savefig(curves_path, dpi=200)
    plt.show()
    plt.close(fig)

    # Five highest-confidence errors of the proposed model.
    proposed_probabilities = all_probabilities["Proposed (Ours)"]
    proposed_predictions = (
        proposed_probabilities >= 0.5
    ).astype(int)

    incorrect = np.where(proposed_predictions != y_test)[0]

    if len(incorrect) > 0:
        confidence = np.where(
            proposed_predictions[incorrect] == 1,
            proposed_probabilities[incorrect],
            1 - proposed_probabilities[incorrect]
        )

        selected_order = np.argsort(-confidence)[:5]
        selected = incorrect[selected_order]

        failures = candidate_test.iloc[selected].copy()

        failures["predicted_probability_suitable"] = (
            proposed_probabilities[selected]
        )
        failures["predicted_label"] = proposed_predictions[selected]
        failures["confidence_in_prediction"] = confidence[selected_order]

        def explain_error(true_label, predicted_label):
            if true_label == 0 and predicted_label == 1:
                return (
                    "False suitable prediction. The model may not "
                    "capture the cross-class or room/attendance "
                    "context fully represented in the constructed "
                    "target labels."
                )

            return (
                "False unsuitable prediction. The model may be "
                "over-relying on local feature patterns that do "
                "not fully determine the constructed suitability label."
            )

        failures["diagnostic_note"] = [
            explain_error(int(true), int(pred))
            for true, pred in zip(
                failures["true_label"],
                failures["predicted_label"]
            )
        ]

        failures.to_csv(
            results_dir / "proposed_five_failure_cases.csv",
            index=False
        )

    else:
        print("No proposed-model test errors were found.")

    # Persist evaluation context.
    report_metadata = {
        "test_samples": int(len(test_idx)),
        "test_indices_file": "splits/grouped_split_v1.npz",
        "threshold": 0.5,
        "device": str(device),
        "latency_method": (
            "Median batch-one model forward latency; "
            "preprocessing excluded."
        ),
        "selected_proposed_variant": "D_standard_bce",
        "proposed_checkpoint": (
            "saved_models/proposed/best_model.pt"
        )
    }

    (results_dir / "evaluation_metadata.json").write_text(
        json.dumps(report_metadata, indent=2)
    )

    print("\n" + "=" * 70)
    print("UNIFIED EVALUATION COMPLETED")
    print("=" * 70)
    print(comparison.to_string(index=False))
    print("\nSaved outputs in:", results_dir)

    return comparison


if __name__ == "__main__":
    PROJECT = Path(__file__).resolve().parents[1]
    run_unified_evaluation(PROJECT, device="cpu")
