"""Inference pipeline with optional SHAP explanation support for AIC380."""

import os
import json
from pathlib import Path
import numpy as np
import joblib
import torch
import pandas as pd

from src.proposed_model import ProposedTimetableNet

class ModelPredictor:
    """Loads scaled assets and handles single-sample timetabling predictions."""

    def __init__(self, project_dir, device="cpu", use_shap=False):
        self.root = Path(project_dir)
        self.device = torch.device(device)
        self.use_shap = use_shap

        prep_dir = self.root / "saved_models/preprocessors"
        with open(prep_dir / "inference_config.json", "r") as f:
            self.config = json.load(f)

        self.features = self.config["feature_columns"]
        self.scaler = joblib.load(prep_dir / "standard_scaler.pkl")

        checkpoint_path = self.root / "saved_models/proposed/best_model.pt"
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model = ProposedTimetableNet(**checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.explainer = None
        if self.use_shap:
            import shap
            background_path = prep_dir / "shap_background_scaled.npy"
            self.background = np.load(background_path)

            def predict_fn(numpy_array):
                tensor = torch.tensor(numpy_array, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    logits = self.model(tensor)
                    probs = torch.sigmoid(logits)
                return probs.cpu().numpy().reshape(-1, 1)

            self.explainer = shap.Explainer(predict_fn, self.background)

    def predict(self, sample):
        """Accepts raw feature dictionaries, lists, or numpy arrays and returns prediction results."""
        if isinstance(sample, dict):
            df = pd.DataFrame([sample])[self.features]
        elif isinstance(sample, (list, np.ndarray)):
            sample_arr = np.asarray(sample).flatten()
            if len(sample_arr) != len(self.features):
                raise ValueError(f"Expected exactly {len(self.features)} features, got {len(sample_arr)}")
            df = pd.DataFrame([sample_arr], columns=self.features)
        else:
            raise ValueError("Sample must be a dictionary, list, or numpy array.")

        scaled_features = self.scaler.transform(df).astype(np.float32)

        tensor = torch.tensor(scaled_features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logit = self.model(tensor)
            probability = torch.sigmoid(logit).item()

        prediction = 1 if probability >= self.config["decision_threshold"] else 0
        label_name = self.config["target_labels"][str(prediction)]

        results = {
            "suitable_probability": float(probability),
            "prediction": int(prediction),
            "prediction_label": label_name
        }

        if self.use_shap and self.explainer is not None:
            shap_values = self.explainer(scaled_features)
            contributions = shap_values.values[0].tolist()
            results["feature_shap_values"] = {
                feat: float(val)
                for feat, val in zip(self.features, contributions)
            }

        return results
