"""Saved empirical tables and history-only Torch quantile lookup."""

import json

import numpy as np
import torch
from torch import nn

from .grouped import GROUPS, Table
from .metrics import LEVELS


def save_table(path, table, source):
    with path.open("xb") as f:
        np.savez(
            f,
            group=table.group,
            values=table.values,
            counts=table.counts,
            median_scale=table.median_scale,
            fallback=table.fallback,
            reasons=json.dumps(table.reasons),
            source=json.dumps(source),
            levels=LEVELS,
        )


def load_table(path, source):
    with np.load(path, allow_pickle=False) as f:
        if json.loads(f["source"].item()) != source or not np.array_equal(f["levels"], LEVELS):
            raise ValueError("table/source mismatch")
        group = f["group"].item()
        if group not in GROUPS:
            raise ValueError("invalid table group")
        t = source["horizon"]
        n = f["fallback"].shape[1]
        if n != len(LEVELS) or f["fallback"].shape != (t, len(LEVELS)):
            raise ValueError("bad fallback shape")
        values = f["values"]
        if values.ndim != 2 or values.shape[1] != len(LEVELS):
            raise ValueError("bad quantile table shape")
        return Table(
            group,
            values,
            f["counts"],
            f["median_scale"],
            f["fallback"],
            json.loads(f["reasons"].item()),
        )


class TorchCalibrator(nn.Module):
    """Lookup uses prediction moments and origins, without any target observations."""

    def __init__(self, table, horizon, nodes):
        super().__init__()
        if horizon < 1 or nodes < 1:
            raise ValueError("positive dimensions required")
        expected = {
            "global": 1,
            "horizon": horizon,
            "node": nodes,
            "node_hour": nodes * 24,
            "node_horizon": nodes * horizon,
            "node_horizon_hour": nodes * horizon * 24,
        }
        if table.values.shape != (expected[table.group], len(LEVELS)) or table.fallback.shape != (
            horizon,
            len(LEVELS),
        ):
            raise ValueError("table/forecast dimension mismatch")
        self.group = table.group
        self.t, self.n = horizon, nodes
        self.register_buffer("values", torch.from_numpy(table.values.copy()))
        self.register_buffer("fallback", torch.from_numpy(table.fallback.copy()))

    def forward(self, mean, variance, origins):
        if mean.ndim == 4:
            if mean.shape[-1] != 1:
                raise ValueError("expected scalar target")
            mean = mean[..., 0]
        if variance.ndim == 4:
            variance = variance[..., 0]
        if (
            mean.shape[1:] != (self.t, self.n)
            or variance.shape != mean.shape
            or origins.shape != (len(mean),)
        ):
            raise ValueError("moment shape mismatch")
        h = torch.arange(self.t, device=mean.device)[None, :, None]
        n = torch.arange(self.n, device=mean.device)[None, None, :]
        if self.group == "global":
            key = torch.zeros_like(h + n)
        elif self.group == "horizon":
            key = h + torch.zeros_like(n)
        elif self.group == "node":
            key = n + torch.zeros_like(h)
        else:
            hour = ((origins[:, None, None] + h) % 288) // 12
            if self.group == "node_hour":
                key = n * 24 + hour
            elif self.group == "node_horizon":
                key = n * self.t + h
            else:
                key = (n * self.t + h) * 24 + hour
        q = self.values[key]
        q = torch.where(torch.isfinite(q), q, self.fallback[None, :, None, :])
        return mean[..., None] + variance.clamp_min(1e-12).sqrt()[..., None] * q
