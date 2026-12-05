"""pct_change: window_scale, but the price_level columns become the bar-to-bar percent change.

PURPOSE:  Normaliser `pct_change`: port of the old price_norm_mode="pct_change": price_level columns -> 100 *
          (x_t / x_{t-1} - 1), first bar 0, clipped to +-price_pct_clip; other kinds as window_scale.
TAGS:     normalizer, pct change, price level, window scale, clip, torch, port, component
PITFALLS: the first output bar is 0 even when earlier rows were gathered (faithful to the old path); the percent
          change ignores the scaler and price_ref; other kinds clip at `clip`, price_level at `price_pct_clip`.
"""

from dataclasses import dataclass

import torch

from nig_timenet_torch.data.store.normalizers import NORMALIZERS
from nig_timenet_torch.data.store.normalizers.window_scale import RULES, WindowScaleParams, scale


@dataclass(frozen=True)
class PctChangeParams(WindowScaleParams):
    price_pct_clip: float = 100.0


def _pct(xo: torch.Tensor, xs: torch.Tensor, p: PctChangeParams) -> torch.Tensor:
    out = torch.zeros_like(xo)
    prev, cur = xo[:, :-1], xo[:, 1:]
    r = 100.0 * (cur / prev - 1.0)
    out[:, 1:] = torch.where(torch.isfinite(r) & (prev > 0), r, torch.zeros_like(r))
    return out


@NORMALIZERS.register("pct_change", params=PctChangeParams,
                      description="window_scale with price_level columns as percent change",
                      fit=lambda sample_x, kinds, p: {})
def pct_change(x: torch.Tensor, kinds: tuple[str, ...], p: PctChangeParams, state: dict) -> torch.Tensor:
    return scale(x, kinds, p, {**RULES, "price_level": _pct}, {"price_level": "price_pct_clip"})
