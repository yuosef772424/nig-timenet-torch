"""Modular model regime inputs

PURPOSE: Regime inputs of the modular model: window_stats turns the scaled input window into per-channel regime
    statistics (std over the window, mean of the last bars, last value) that the router reads, without gradient.
TAGS: regime, router input, window statistics, scaled input, detached, modular model
PITFALLS: reads the input AFTER the stem's train-fitted InputScaler (a non-registered reference to it, so the scaler
    state is saved once, in the stem; fit_scalers fits it first); the output is detached; the window std of the first
    selected channel is column 0 of the output (fixed_regime bins on it).
"""

import torch
from torch import nn

from nig_timenet_torch.model.modular.registry import REGIME_INPUTS
from nig_timenet_torch.model.modular.settings import RegimeSettings

__all__ = ["WindowStats"]


class WindowStats(nn.Module):
    """x (B, T, F) -> [std over T, mean of the last ``recent_bars``, last value] per channel, (B, 3 * C), detached."""

    def __init__(self, s: RegimeSettings, n_features: int, scaler: nn.Module | None):
        super().__init__()
        object.__setattr__(self, "_scaler", scaler)   # owned (and registered) by the stem
        self.channels = tuple(s.channels) or tuple(range(n_features))
        if max(self.channels) >= n_features:
            raise ValueError(f"regime channels {self.channels} exceed the {n_features} input features")
        self.recent = s.recent_bars

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._scaler is not None:
            x = self._scaler(x)
        x = x[..., list(self.channels)]
        return torch.cat([x.std(dim=1, unbiased=False), x[:, -self.recent:].mean(dim=1), x[:, -1]], dim=-1)


def _window_stats(s: RegimeSettings, n_features: int, scaler: nn.Module | None) -> tuple[nn.Module, int]:
    mod = WindowStats(s, n_features, scaler)
    return mod, 3 * len(mod.channels)


REGIME_INPUTS.register("window_stats", _window_stats, version=1,
                       doc="per channel: window std, mean of the last bars, last value (scaled input, no gradient)")
