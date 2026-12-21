
"""Training pipeline for the proposed AIC380 Lab 4 architecture."""

from pathlib import Path
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.proposed_model import ProposedTimetableNet
from src.data_pipeline import load_assignment_data


class BinaryFocalLoss(nn.Module):
    """Binary focal loss operating on classification logits."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        probabilities = torch.sigmoid(logits)

        pt = torch.where(
            targets == 1,
            probabilities,
            1.0 - probabilities
        )

        focal_factor = (1.0 - pt).pow(self.gamma)

        return (focal_factor * bce).mean()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_preprocessing(project_dir, data):
    """Check the saved scaler output against Assignment 3 arrays."""

    root = Path(project_dir)

    saved = np.load(
        root / "preprocessing/scaled_datasets_v1.npz",
        allow_pickle=False
    )

    checks = [
        ("train_idx", "X_train", "y_train"),
        ("val_idx", "X_val", "y_val"),
        ("test_idx", "X_test", "y_test")
    ]

    for index_key, x_key, y_key in checks:
        indices = data[index_key]

        if not np.allclose(
            data["X_scaled"][indices],
            saved[x_key],
            rtol=1e-5,
            atol=1e-6
        ):
            raise ValueError(
                f"Preprocessing mismatch in {x_key}."
            )

        if not np.array_equal(
            data["y"][indices].astype(np.int64),
            saved[y_key].astype(np.int64)
        ):
            raise ValueError(
                f"Label mismatch in {y_key}."
            )

    return True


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

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Empty data loader.")

    return total_loss / total_samples


def train_proposed(
    project_dir,
    epochs=100,
    patience=8,
    learning_rate=0.001,
    batch_size=256,
    seed=42,
    gamma=2.0,
    device=None
):
    root = Path(project_dir)

    if not root.exists():
        raise FileNotFoundError(root)

    set_seed(seed)

    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading Assignment 3 data...")
    data = load_assignment_data(
        root, batch_size=batch_size
    )

    print("Verifying saved preprocessing...")
    verify_preprocessing(root, data)
    print("Preprocessing verification passed.")

    model = ProposedTimetableNet(
        input_dim=13,
        use_attention=True,
        use_residual=True,
        dropout=0.20
    ).to(device)

    criterion = BinaryFocalLoss(gamma=gamma)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    checkpoint_dir = root / "saved_models/proposed"
    results_dir = root / "results/lab4"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        checkpoint_dir / "best_model.pt"
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    print(f"Device: {device}")
    print(f"Training samples: {len(data['train_idx'])}")
    print(f"Validation samples: {len(data['val_idx'])}")
    print("Test samples are reserved for final evaluation.")
    print("Loss: Binary Focal Loss")
    print("-" * 65)

    for epoch in range(1, epochs + 1):

        train_loss = run_epoch(
            model,
            data["train_loader"],
            criterion,
            device,
            optimizer=optimizer
        )

        val_loss = run_epoch(
            model,
            data["val_loader"],
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        improved = val_loss < best_loss

        if improved:
            best_loss = val_loss
            best_epoch = epoch
            wait = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            checkpoint = {
                "model_state_dict": best_state,
                "model_config": {
                    "input_dim": 13,
                    "use_attention": True,
                    "use_residual": True,
                    "dropout": 0.20
                },
                "best_epoch": best_epoch,
                "best_val_loss": best_loss,
                "seed": seed,
                "loss": "BinaryFocalLoss",
                "gamma": gamma
            }

            torch.save(checkpoint, checkpoint_path)

        else:
            wait += 1

        print(
            f"Epoch {epoch:03d} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"{'Best' if improved else 'No improvement'}"
        )

        if wait >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_loss
    history["parameters"] = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    history["seed"] = seed
    history["optimizer"] = "Adam"
    history["learning_rate"] = learning_rate
    history["loss"] = "BinaryFocalLoss"
    history["gamma"] = gamma
    history["batch_size"] = batch_size
    history["device"] = device

    history_path = (
        results_dir / "proposed_training_history.json"
    )

    history_path.write_text(
        json.dumps(history, indent=2)
    )

    print("\nTraining completed.")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_loss)
    print("Parameters:", history["parameters"])
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)

    return model, history
