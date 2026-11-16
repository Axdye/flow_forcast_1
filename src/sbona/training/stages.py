"""Explicit training stages and optimizer construction."""

from __future__ import annotations

import torch
from torch import nn


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("optimizer would be empty: no trainable parameters")
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def parameter_report(model: nn.Module) -> dict[str, object]:
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    return {
        "trainable_names": [name for name, _ in named],
        "trainable_parameters": int(sum(p.numel() for _, p in named)),
        "all_parameters": int(sum(p.numel() for p in model.parameters())),
    }
