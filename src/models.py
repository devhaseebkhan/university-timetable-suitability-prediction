
"""Checkpoint-compatible neural network architectures for AIC380."""

import torch
import torch.nn as nn


class StandardMLP(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


class ResidualBlock(nn.Module):
    def __init__(self, width=128):
        super().__init__()

        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(width, width)
        )

        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class ResidualMLP(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU()
        )

        self.residual = ResidualBlock(128)
        self.output_layer = nn.Linear(128, 1)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.residual(x)
        return self.output_layer(x).squeeze(1)


class CNN1D(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(64, 1)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x).squeeze(1)
