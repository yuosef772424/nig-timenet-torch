"""normalize: apply a registered normaliser spec to gathered bars (and fit it on train rows).

PURPOSE:  `apply_normalizer(x, kinds, spec, state)` and `fit_normalizer(sample_x, kinds, spec)`: the one place that
          resolves a normaliser spec and calls it; the store channel (P6) calls these.
TAGS:     normalizer, apply, fit, state, spec, resolve, store channel, torch
PITFALLS: `state` is what `fit_normalizer` returned ({} for a stateless normaliser) and must come from TRAIN rows only;
          the kinds tuple is the column kinds in x's channel order; x is (B, S, C) with S >= max(window, stats_bars).
"""

from collections.abc import Mapping

import torch

from nig_timenet_torch.data.store.normalizers import resolve

__all__ = ["apply_normalizer", "fit_normalizer"]


def apply_normalizer(x: torch.Tensor, kinds: tuple[str, ...], spec: Mapping, state: dict | None = None) -> torch.Tensor:
    """Tensor[B, S, C] -> Tensor[B, window, C] through the normaliser named by `spec`."""
    comp, p = resolve(spec)
    return comp.fn(x, tuple(kinds), p, state or {})


def fit_normalizer(sample_x: torch.Tensor, kinds: tuple[str, ...], spec: Mapping) -> dict:
    """The normaliser's state fitted on `sample_x` (train rows, (N, S, C))."""
    comp, p = resolve(spec)
    return comp.decl["fit"](sample_x, tuple(kinds), p)
