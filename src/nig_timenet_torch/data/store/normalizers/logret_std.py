"""logret_std: log_return columns divided by their standard deviation over the statistics rows.

PURPOSE:  Normaliser `logret_std`: a log_return column -> x / std(last stats_bars rows), not centred; every other kind
          as in window_scale; stateless, clipped to +-clip.
TAGS:     normalizer, log return, std, volatility scaling, window scale, clip, torch, component
PITFALLS: std is the population std (ddof 0) of the raw column, so a mean drift stays in the output (log returns are
          not centred); a constant column becomes 0; a std below eps divides by eps.
"""

from dataclasses import dataclass

import torch

from nig_timenet_torch.data.store.normalizers import NORMALIZERS
from nig_timenet_torch.data.store.normalizers.window_scale import RULES, WindowScaleParams, scale


@dataclass(frozen=True)
class LogretStdParams(WindowScaleParams):
    pass


def _by_std(xo: torch.Tensor, xs: torch.Tensor, p: LogretStdParams) -> torch.Tensor:
    return xo / torch.clamp(xs.std(dim=1, unbiased=False, keepdim=True), min=p.eps)


@NORMALIZERS.register("logret_std", params=LogretStdParams,
                      description="log returns divided by their std over stats_bars; other kinds as window_scale",
                      fit=lambda sample_x, kinds, p: {})
def logret_std(x: torch.Tensor, kinds: tuple[str, ...], p: LogretStdParams, state: dict) -> torch.Tensor:
    return scale(x, kinds, p, {**RULES, "log_return": _by_std})
