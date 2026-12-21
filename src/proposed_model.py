
"""Custom dual-branch attention residual architecture for AIC380 Lab 4."""

import torch
import torch.nn as nn


class AttentionGate(nn.Module):
    """Feature recalibration using learned channel-wise gates."""

    def __init__(self, width=96, reduction=4):
        super().__init__()

        hidden = max(width // reduction, 8)

        self.gate = nn.Sequential(
            nn.Linear(width, hidden),
            nn.ReLU(),
            nn.Linear(hidden, width),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.gate(x)
        return x * weights


class ResidualRefinementBlock(nn.Module):
    """Residual feature refinement."""

    def __init__(self, width=96, dropout=0.20):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width)
        )

        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.layers(x))


class ProposedTimetableNet(nn.Module):
    """
    Dual-branch attention residual network.

    Input feature order:
    0 start_slot
    1 duration
    2 class_limit
    3 room_capacity
    4 time_penalty
    5 room_penalty
    6-12 day_0 ... day_6

    Output: one binary classification logit per sample.
    """

    def __init__(
        self,
        input_dim=13,
        use_attention=True,
        use_residual=True,
        dropout=0.20
    ):
        super().__init__()

        if input_dim != 13:
            raise ValueError("Expected exactly 13 input features.")

        self.temporal_indices = [0, 1, 6, 7, 8, 9, 10, 11, 12]
        self.resource_indices = [2, 3, 4, 5]

        self.register_buffer(
            "temporal_index",
            torch.tensor(self.temporal_indices, dtype=torch.long)
        )
        self.register_buffer(
            "resource_index",
            torch.tensor(self.resource_indices, dtype=torch.long)
        )

        # Branch A: temporal features (9 -> 64)
        self.temporal_branch = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # Branch B: resource features (4 -> 32)
        self.resource_branch = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        # Feature fusion: 64 + 32 = 96
        self.use_attention = use_attention
        self.use_residual = use_residual

        self.attention = (
            AttentionGate(96) if use_attention else nn.Identity()
        )

        self.residual_block = (
            ResidualRefinementBlock(96, dropout)
            if use_residual else nn.Sequential(
                nn.Linear(96, 96),
                nn.ReLU()
            )
        )

        self.classifier = nn.Sequential(
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        temporal = x.index_select(1, self.temporal_index)
        resource = x.index_select(1, self.resource_index)

        temporal_features = self.temporal_branch(temporal)
        resource_features = self.resource_branch(resource)

        fused = torch.cat(
            [temporal_features, resource_features],
            dim=1
        )

        attended = self.attention(fused)
        refined = self.residual_block(attended)

        return self.classifier(refined).squeeze(1)
