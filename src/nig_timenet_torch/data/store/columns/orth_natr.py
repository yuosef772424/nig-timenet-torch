"""orth_natr: multi-horizon momentum made rank-orthogonal to NATR at each time.

PURPOSE:  Column `orth_natr`: MOM_ORTH_NATR = rank residual of the z-scored mean of the horizons' momentum on NATR
          across the coins at each time, in about [-1, 1]; native numpy port of data.context.build_orth.
TAGS:     column, cross asset, panel, momentum, orthogonal, natr, residual, cross section, past, component
PITFALLS: needs min_assets coins with values at a time (else 0); changes when a coin is added; RAM is a few
          (times x coins) float64 matrices; the rank residual is vectorised over rows (column_kernels), equal to the
          old per-row pandas loop; rolling median and NATR still come from pandas / pandas_ta (C code, not apply).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nig_timenet_torch.data.context import _natr
from nig_timenet_torch.data.store import column_kernels as ck
from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars

MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class OrthNatrParams:
    horizons: tuple[int, ...] = (1, 3, 6, 12, 24)
    natr_length: int = 14
    min_assets: int = 5
    norm_window: int = 32
    clip: float = 5.0
    eps: float = 1e-8


def _outputs(p: OrthNatrParams) -> tuple[str, ...]:
    return ("MOM_ORTH_NATR",)


def _z_scores(close: np.ndarray, h: int, p: OrthNatrParams) -> np.ndarray:
    """The coin's h-bar momentum (percent log return) over its robust rolling scale, clipped."""
    lc = np.log(np.maximum(close, 1e-12))
    r = (lc - np.r_[np.full(h, np.nan), lc[:-h]]) * 100.0
    roll = pd.Series(r).rolling(p.norm_window, min_periods=p.norm_window)   # C code (skip list), not rolling.apply
    mag = MAD_TO_STD * pd.Series(np.abs(r)).rolling(p.norm_window, min_periods=p.norm_window).median().to_numpy()
    fallback = roll.std(ddof=0).to_numpy()
    mag = np.where(mag >= p.eps, mag, np.maximum(fallback, p.eps))
    return np.clip(r / mag, -p.clip, p.clip)


def _row_scaled(mat: np.ndarray, eps: float) -> np.ndarray:
    """Each row divided by its population std over the finite entries (NaN where that std is <= eps)."""
    fin = np.isfinite(mat)
    cnt = fin.sum(1)
    mean = np.where(fin, mat, 0.0).sum(1) / np.where(cnt == 0, np.nan, cnt)
    sd = np.sqrt((np.where(fin, mat - mean[:, None], 0.0) ** 2).sum(1) / np.where(cnt == 0, np.nan, cnt))
    return mat / np.where(sd > eps, sd, np.nan)[:, None]


def _matrix(names: list, pos: dict, rows: int, series: dict) -> np.ndarray:
    mat = np.full((rows, len(names)), np.nan)
    for j, n in enumerate(names):
        mat[pos[n], j] = series[n]
    return mat


@COLUMNS.register("orth_natr", params=OrthNatrParams,
                  description="multi-horizon momentum made rank-orthogonal to NATR at each time",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: max(p.horizons) + p.norm_window + p.natr_length, look="past", scope="panel")
def orth_natr(panel: dict[str, Bars], p: OrthNatrParams) -> dict[str, np.ndarray]:
    names = list(panel)
    ts_all = np.unique(np.concatenate([b.ts for b in panel.values()]))
    pos = {n: np.searchsorted(ts_all, panel[n].ts) for n in names}
    mom = 0.0
    for h in p.horizons:
        z = {n: _z_scores(panel[n]["close"], int(h), p) for n in names}
        mom = mom + _row_scaled(_matrix(names, pos, len(ts_all), z), p.eps)
    natr = {n: np.asarray(_natr(column_math.frame_of(panel[n]), p.natr_length), dtype=np.float64) for n in names}
    res = ck.rank_residual(mom / len(p.horizons), _matrix(names, pos, len(ts_all), natr), p.min_assets)
    return {n: np.nan_to_num(res[pos[n], j], nan=0.0) for j, n in enumerate(names)}
