"""Normaliser components of the store channel: the learned or per-window map from gathered bars to model inputs.

PURPOSE:  The NORMALIZERS registry and `resolve(spec)` (imports the catalog, then resolves the spec strictly).
          Contract: docs/plans/2026-12-05-p3-p6-spec.md ("NORMALIZERS (P5)").
TAGS:     normalizer, NORMALIZERS registry, resolve, kinds, window, stats_bars, fit, transform, torch, component
PITFALLS: registered fn is transform(x[B, S, C], kinds, p, state) -> [B, window, C] with S = max(window, stats_bars);
          statistics use the LAST stats_bars rows, the output the LAST window rows; decl `fit(sample_x, kinds, p)` runs
          on TRAIN rows only and returns {} when stateless; a kind with no rule raises; resolve imports the catalog
          lazily (the modules import this one).
"""

from collections.abc import Mapping

from nig_timenet_torch.core.components import Component, ComponentRegistry

__all__ = ["NORMALIZERS", "resolve"]

NORMALIZERS = ComponentRegistry("normalizer", required=("description", "fit"))


def resolve(spec: Mapping) -> tuple[Component, object]:
    """``{"name", "params"}`` -> (component, params); registers every catalogued normaliser first."""
    from nig_timenet_torch.data.store.normalizers import catalog as _catalog  # noqa: F401
    return NORMALIZERS.resolve(spec)
