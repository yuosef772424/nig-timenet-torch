"""sample_set: the SampleIndex of a store with its filters, warm-up and targets taken from the column engine.

PURPOSE:  `build_samples(...)` -> (SampleIndex, target reports per role): computes filter, input and target columns,
          applies filters and warm-up, drops anchors with a NaN target or a non-finite input in their window.
TAGS:     samples, sample set, index, filters, warm-up, targets, column engine, target report, P4
PITFALLS: ONE FrameView of settings.frame serves the engine and the index; a filter column must have one output and is
          True where value > 0.5 (NaN = False); the warm-up is the max over the `inputs` specs only (the filters and
          targets are not inputs); the NaN drop (targets, input windows) runs after the roles are set, so a role may
          lose samples the embargo already counted; report keys are "<column>.<output>"; two targets giving one key
          raise.
"""

import numpy as np

from nig_timenet_torch.core.data_channel import SampleIndex
from nig_timenet_torch.data.store import column_engine as eng
from nig_timenet_torch.data.store.columns import COLUMNS
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.index import IndexSettings, build_index, filter_key, gather_span
from nig_timenet_torch.data.store.reader import RawStore, open_store
from nig_timenet_torch.data.store.target_report import target_report

__all__ = ["build_samples"]


def _filter_array(view: FrameView, spec) -> np.ndarray:
    cols = eng.load(view, view.frame, spec)
    if len(cols) != 1:
        raise ValueError(f"filter {spec!r} has {len(cols)} outputs {list(cols)}: a filter column has exactly one")
    v = np.asarray(next(iter(cols.values())), dtype=np.float64)
    return np.nan_to_num(v, nan=0.0) > 0.5


def _warmup(inputs) -> int:
    out = 0
    for spec in inputs:
        comp, p = COLUMNS.resolve(spec)
        out = max(out, int(comp.decl["warmup"](p)))
    return out


def _target_values(view: FrameView, targets) -> dict[str, np.ndarray]:
    values = {}
    for spec in targets:
        for out, arr in eng.load(view, view.frame, spec).items():
            key = f"{spec['name']}.{out}"
            if key in values:
                raise ValueError(f"two targets give the report key {key!r}: use each target column once")
            values[key] = np.asarray(arr, dtype=np.float64)
    return values


def _finite_windows(view: FrameView, inputs, anchors: np.ndarray, span: int) -> np.ndarray:
    """True for anchors whose gathered rows (anchor - span + 1 .. anchor) hold only finite input values."""
    bad = np.zeros(view.n, dtype=bool)
    for spec in inputs:
        for arr in eng.load(view, view.frame, spec).values():
            bad |= ~np.isfinite(np.asarray(arr))
    cs = np.r_[0, np.cumsum(bad, dtype=np.int64)]
    return (cs[anchors + 1] - cs[anchors + 1 - span]) == 0


def _drop(index: SampleIndex, keep: np.ndarray) -> SampleIndex:
    """`index` without the positions where `keep` is False (roles renumbered)."""
    new = np.cumsum(keep) - 1
    roles = {k: new[p[keep[p]]] for k, p in index.roles.items()}
    return SampleIndex(index.anchor[keep], index.coin[keep], index.time[keep], roles)


def build_samples(store, settings: IndexSettings, inputs=(), targets=(), workers: int = 1,
                  report=print, view: FrameView | None = None) -> tuple[SampleIndex, dict]:
    """The index of `settings` over `store` (path or RawStore) and the target reports per role; `view` = an already
    built FrameView of settings.frame (the channel passes its own, so the frame is read once)."""
    st = store if isinstance(store, RawStore) else open_store(store)
    view = view or FrameView(st, settings.frame)
    eng.ensure(view, settings.frame, [*settings.filters, *inputs, *targets], workers=workers, report=report)
    filters = {filter_key(s): _filter_array(view, s) for s in settings.filters}
    index = build_index(view, settings, filters, warmup=_warmup(inputs))
    values = _target_values(view, targets)
    keep = _finite_windows(view, inputs, index.anchor, gather_span(settings))
    for v in values.values():
        keep &= np.isfinite(v[index.anchor])
    index = _drop(index, keep)
    return index, {k: target_report(view, index, v) for k, v in values.items()}
