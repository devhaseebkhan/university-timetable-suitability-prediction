
"""Controlled ablation experiments for AIC380 Lab 4."""

from pathlib import Path
import copy
import json
import random
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.proposed_model import ProposedTimetableNet
from src.train_proposed import BinaryFocalLoss
from src.data_pipeline import load_assignment_data
from src.evaluation import calculate_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path, device):
    try:
        return torch.load(
            path, map_location=device, weights_only=True
        )
    except TypeError:
        return torch.load(path, map_location=device)


def make_loaders(data, batch_size, seed):
    """Create deterministic loaders with identical sample ordering."""

    X = data["X_scaled"]
    y = data["y"].astype(np.float32)

    train_dataset = TensorDataset(
        torch.tensor(X[data["train_idx"]], dtype=torch.float32),
        torch.tensor(y[data["train_idx"]], dtype=torch.float32)
    )

    val_dataset = TensorDataset(
        torch.tensor(X[data["val_idx"]], dtype=torch.float32),
        torch.tensor(y[data["val_idx"]], dtype=torch.float32)
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(features)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            count = labels.size(0)
            total_loss += loss.item() * count
            total_samples += count

    if total_samples == 0:
        raise ValueError("Data loader is empty.")

    return total_loss / total_samples


def evaluate_validation(model, loader, device):
    model.eval()

    targets = []
    probabilities = []

    with torch.no_grad():
        for features, labels in loader:
            logits = model(features.to(device))
            probs = torch.sigmoid(logits)

            probabilities.extend(probs.cpu().numpy())
            targets.extend(labels.numpy())

    targets = np.asarray(targets).astype(int)
    probabilities = np.asarray(probabilities)

    result = calculate_metrics(targets, probabilities)

    result["macro_f1"] = f1_score(
        targets,
        (probabilities >= 0.5).astype(int),
        average="macro",
        zero_division=0
    )

    result["pr_auc"] = average_precision_score(
        targets, probabilities
    )

    return result


def train_variant(
    model,
    train_loader,
    val_loader,
    criterion,
    checkpoint_path,
    device,
    epochs=100,
    patience=8,
    learning_rate=0.001
):
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(1, epochs + 1):

        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        val_loss = run_epoch(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        improved = val_loss < best_loss

        if improved:
            best_loss = val_loss
            best_epoch = epoch
            wait = 0

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_loss
                },
                checkpoint_path
            )
        else:
            wait += 1

        print(
            f"Epoch {epoch:03d} | "
            f"Train {train_loss:.6f} | "
            f"Val {val_loss:.6f} | "
            f"{'Best' if improved else 'No improvement'}"
        )

        if wait >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("No best checkpoint was created.")

    model.load_state_dict(best_state)

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_loss

    return model, history


def count_parameters(model):
    return sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )


def run_ablation_study(
    project_dir,
    seed=42,
    batch_size=256,
    epochs=100,
    patience=8,
    learning_rate=0.001,
    device="cpu"
):
    root = Path(project_dir)
    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    data = load_assignment_data(
        root, batch_size=batch_size
    )

    # Verify the same preprocessing artifacts used in Assignment 3.
    saved = np.load(
        root / "preprocessing/scaled_datasets_v1.npz"
    )

    for idx_name, saved_name in [
        ("train_idx", "X_train"),
        ("val_idx", "X_val")
    ]:
        indices = data[idx_name]

        if not np.allclose(
            data["X_scaled"][indices],
            saved[saved_name],
            rtol=1e-5,
            atol=1e-6
        ):
            raise ValueError(
                f"Preprocessing mismatch: {saved_name}"
            )

    ablation_dir = root / "saved_models/ablations"
    results_dir = root / "results/lab4"

    ablation_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    full_checkpoint = (
        root / "saved_models/proposed/best_model.pt"
    )

    if not full_checkpoint.exists():
        raise FileNotFoundError(
            "Full proposed checkpoint is missing."
        )

    # A: Use the already-trained complete model.
    print("\n" + "=" * 65)
    print("EXPERIMENT A: FULL PROPOSED MODEL")
    print("=" * 65)

    full_data = load_checkpoint(full_checkpoint, device)

    full_model = ProposedTimetableNet(
        **full_data["model_config"]
    ).to(device)

    full_model.load_state_dict(
        full_data["model_state_dict"]
    )

    # Preserve a copy of the full model in the ablation archive.
    shutil.copy2(
        full_checkpoint,
        ablation_dir / "A_full_proposed.pt"
    )

    set_seed(seed)
    _, val_loader = make_loaders(
        data, batch_size, seed
    )

    rows = []

    full_metrics = evaluate_validation(
        full_model, val_loader, device
    )

    rows.append({
        "variant": "A_full",
        "description": "Full architecture with Focal Loss",
        "parameters": count_parameters(full_model),
        "best_epoch": full_data["best_epoch"],
        "best_val_loss": full_data["best_val_loss"],
        **{
            k: v for k, v in full_metrics.items()
            if k != "confusion_matrix"
        }
    })

    # B, C and D configurations.
    variants = [
        {
            "name": "B_without_attention",
            "description": "Full model without attention",
            "attention": False,
            "residual": True,
            "loss": "focal"
        },
        {
            "name": "C_without_residual",
            "description": "Full model without residual refinement",
            "attention": True,
            "residual": False,
            "loss": "focal"
        },
        {
            "name": "D_standard_bce",
            "description": "Full model with standard BCE loss",
            "attention": True,
            "residual": True,
            "loss": "bce"
        }
    ]

    for variant in variants:
        print("\n" + "=" * 65)
        print("EXPERIMENT:", variant["name"])
        print("=" * 65)

        # Reset seed before model creation and training.
        set_seed(seed)

        train_loader, val_loader = make_loaders(
            data, batch_size, seed
        )

        model = ProposedTimetableNet(
            input_dim=13,
            use_attention=variant["attention"],
            use_residual=variant["residual"],
            dropout=0.20
        )

        if variant["loss"] == "focal":
            criterion = BinaryFocalLoss(gamma=2.0)
        else:
            criterion = nn.BCEWithLogitsLoss()

        checkpoint_path = (
            ablation_dir / f"{variant['name']}.pt"
        )

        model, history = train_variant(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            checkpoint_path=checkpoint_path,
            device=device,
            epochs=epochs,
            patience=patience,
            learning_rate=learning_rate
        )

        metrics = evaluate_validation(
            model, val_loader, device
        )

        history["variant"] = variant["name"]
        history["loss"] = variant["loss"]
        history["seed"] = seed
        history["learning_rate"] = learning_rate
        history["parameters"] = count_parameters(model)

        history_path = (
            results_dir / f"{variant['name']}_history.json"
        )

        history_path.write_text(
            json.dumps(history, indent=2)
        )

        rows.append({
            "variant": variant["name"],
            "description": variant["description"],
            "parameters": count_parameters(model),
            "best_epoch": history["best_epoch"],
            "best_val_loss": history["best_val_loss"],
            **{
                k: v for k, v in metrics.items()
                if k != "confusion_matrix"
            }
        })

    # Compile results.
    df = pd.DataFrame(rows)

    # Improvement of full model over each ablated variant.
    for metric in ["macro_f1", "roc_auc", "pr_auc"]:
        df[f"delta_{metric}"] = (
            df.loc[0, metric] - df[metric]
        )

    csv_path = (
        root / "experiments/lab4_ablation_table.csv"
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # Save a copy in results for report generation.
    df.to_csv(
        results_dir / "lab4_ablation_table.csv",
        index=False
    )

    # Plot metric changes relative to the full model.
    import matplotlib.pyplot as plt

    ablated = df.iloc[1:].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(ablated))
    width = 0.25

    ax.bar(
        x - width,
        ablated["delta_macro_f1"],
        width,
        label="Δ Macro-F1"
    )

    ax.bar(
        x,
        ablated["delta_roc_auc"],
        width,
        label="Δ ROC-AUC"
    )

    ax.bar(
        x + width,
        ablated["delta_pr_auc"],
        width,
        label="Δ PR-AUC"
    )

    ax.axhline(0, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Without Attention", "Without Residual", "BCE Loss"],
        rotation=10
    )
    ax.set_ylabel("Full model metric minus variant metric")
    ax.set_title("Ablation Study: Metric Difference")
    ax.legend()
    fig.tight_layout()

    plot_path = (
        results_dir / "ablation_metric_delta.png"
    )

    fig.savefig(plot_path, dpi=200)
    plt.show()
    plt.close(fig)

    print("\n" + "=" * 65)
    print("ABLATION STUDY COMPLETED")
    print("=" * 65)

    print(df.to_string(index=False))
    print("\nCSV:", csv_path)
    print("Plot:", plot_path)
    print("Weights:", ablation_dir)

    return df


if __name__ == "__main__":
    PROJECT = Path(__file__).resolve().parents[1]

    run_ablation_study(
        project_dir=PROJECT,
        seed=42,
        batch_size=256,
        epochs=100,
        patience=8,
        learning_rate=0.001,
        device="cpu"
    )
