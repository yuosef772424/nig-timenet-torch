"""Modular model regime inputs

PURPOSE: Regime inputs the router reads, without gradient: window_stats (per channel of the scaled window: std or
    recent rms, recent mean, last value) and market_stats (the same of the timestamp's market window).
TAGS: regime, router input, window statistics, scaled input, detached, modular model
PITFALLS: reads the input AFTER the stem's train-fitted InputScaler (a non-registered reference to it, so the scaler
    state is saved once, in the stem; fit_scalers fits it first); the output is detached; the window std of the first
    selected channel is column 0 of the output (fixed_regime bins on it); market_stats reads the timestamp group
    (Flow ``group``, split.cross_section): without it every row is its own market (= window_stats).
"""

import torch
from torch import nn

from nig_timenet_torch.model.cross_coin import RelativeInputs
from nig_timenet_torch.model.modular.registry import REGIME_INPUTS
from nig_timenet_torch.model.modular.settings import RegimeSettings

__all__ = ["WindowStats", "MarketStats"]


class WindowStats(nn.Module):
    """x (B, T, F) -> [std over T, mean of the last ``recent_bars``, last value] per channel, (B, 3 * C), detached."""

    def __init__(self, s: RegimeSettings, n_features: int, scaler: nn.Module | None):
        super().__init__()
        object.__setattr__(self, "_scaler", scaler)   # owned (and registered) by the stem
        self.channels = tuple(s.channels) or tuple(range(n_features))
        if max(self.channels) >= n_features:
            raise ValueError(f"regime channels {self.channels} exceed the {n_features} input features")
        self.recent, self.vol_bars = s.recent_bars, s.vol_bars

    def stats(self, x: torch.Tensor) -> torch.Tensor:
        x = x[..., list(self.channels)]
        vol = (x.std(dim=1, unbiased=False) if self.vol_bars == 0
               else x[:, -self.vol_bars:].square().mean(dim=1).sqrt())   # the recent rms: the current regime
        return torch.cat([vol, x[:, -self.recent:].mean(dim=1), x[:, -1]], dim=-1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stats(x if self._scaler is None else self._scaler(x))


class MarketStats(WindowStats):
    """x (B, T, F), group (B,) -> WindowStats of the group-mean window, bar by bar (the market every row of the
    timestamp shares; the mean block of cross_coin.RelativeInputs), (B, 3 * C), detached."""

    reads_flow = ("x", "group")

    @torch.no_grad()
    def forward(self, x: torch.Tensor, group: torch.Tensor | None) -> torch.Tensor:
        if self._scaler is not None:
            x = self._scaler(x)
        n = x.shape[-1]
        market = x if group is None else RelativeInputs()(x, group)[..., 3 * n:]
        return self.stats(market)


def _window_stats(s: RegimeSettings, n_features: int, scaler: nn.Module | None) -> tuple[nn.Module, int]:
    mod = WindowStats(s, n_features, scaler)
    return mod, 3 * len(mod.channels)


def _market_stats(s: RegimeSettings, n_features: int, scaler: nn.Module | None) -> tuple[nn.Module, int]:
    mod = MarketStats(s, n_features, scaler)
    return mod, 3 * len(mod.channels)


REGIME_INPUTS.register("window_stats", _window_stats, version=1, reads=("x",),
                       doc="per channel: window std, mean of the last bars, last value (scaled input, no gradient)")
REGIME_INPUTS.register("market_stats", _market_stats, version=1, reads=("x", "group"),
                       doc="window_stats of the market window (the mean over the rows of the timestamp group)")
