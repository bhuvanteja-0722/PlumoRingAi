"""PyTorch neural-network architectures for the ICU research experiment."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn


class DenseMLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = input_size
        for next_width in hidden_sizes:
            layers.extend((nn.Linear(width, next_width), nn.ReLU(), nn.Dropout(dropout)))
            width = next_width
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width * 2, width), nn.Dropout(dropout),
        )
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(values + self.block(values))


class ResidualMLP(nn.Module):
    def __init__(self, input_size: int, width: int, blocks: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(input_size, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.Sequential(*(ResidualBlock(width, dropout) for _ in range(blocks)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, max(16, width // 2)), nn.GELU(), nn.Dropout(dropout), nn.Linear(max(16, width // 2), 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(values))).squeeze(-1)


def build_network(config: dict[str, Any], input_size: int = 52) -> nn.Module:
    if config.get("architecture") == "residual_mlp":
        return ResidualMLP(input_size, int(config["width"]), int(config["blocks"]), float(config["dropout"]))
    if config.get("architecture") == "dense_mlp":
        return DenseMLP(input_size, [int(value) for value in config["hidden_sizes"]], float(config["dropout"]))
    raise ValueError("Unknown ICU neural-network architecture.")
