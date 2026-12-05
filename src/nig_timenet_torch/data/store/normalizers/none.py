"""none: no normalisation, only the cut to the last `window` rows.

PURPOSE:  Normaliser `none`: the identity on the last `window` rows (every kind passes unchanged); stateless.
TAGS:     normalizer, none, identity, cut, window, component
PITFALLS: values are NOT cleaned: NaN and inf stay; use it when the columns are already per-bar normalised.
"""

from dataclasses import dataclass

import torch

from nig_timenet_torch.data.store.normalizers import NORMALIZERS


@dataclass(frozen=True)
class NoneParams:
    window: int
    stats_bars: int = 0


@NORMALIZERS.register("none", params=NoneParams, description="identity on the last window rows",
                      fit=lambda sample_x, kinds, p: {})
def none(x: torch.Tensor, kinds: tuple[str, ...], p: NoneParams, state: dict) -> torch.Tensor:
    if x.shape[1] < p.window:
        raise ValueError(f"none: got {x.shape[1]} rows, window is {p.window}")
    return x[:, -p.window:]
