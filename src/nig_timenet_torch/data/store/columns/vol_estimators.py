"""vol_estimators: range-based volatility estimators, Amihud illiquidity and Roll spread over w bars.

PURPOSE:  Column `vol_estimators`: PARKINSON_w, GK_w, RS_w, YZ_w, AMIHUD_w, ROLL_SPREAD_w, native numpy (port of the old
          custom_advanced.vol_estimators).
TAGS:     column, custom feature, volatility estimator, parkinson, garman klass, yang zhang, amihud, past, component
PITFALLS: w >= 3 (Yang-Zhang divides by w-1); 0 where a window is undefined (the old fillna); rolling means and
          variances are exact window reductions (column_kernels.roll), equal to pandas within 1e-12.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_kernels as ck
from nig_timenet_torch.data.store.columns import COLUMNS, Bars

_NAMES = ("PARKINSON", "GK", "RS", "YZ", "AMIHUD", "ROLL_SPREAD")
_LN2 = np.log(2.0)


@dataclass(frozen=True)
class VolEstimatorsParams:
    window: int = 20


def _outputs(p: VolEstimatorsParams) -> tuple[str, ...]:
    return tuple(f"{n}_{p.window}" for n in _NAMES)


def _lr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(a, ck.EPS) / np.maximum(b, ck.EPS))


def _zero_nan(x: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(x), 0.0, x)


def _range_vols(bars: Bars, w: int) -> list[np.ndarray]:
    o, h, lo, c = bars["open"], bars["high"], bars["low"], bars["close"]
    u, dn, cc, hl = _lr(h, o), _lr(lo, o), _lr(c, o), _lr(h, lo)
    overnight = _lr(o, np.r_[np.nan, c[:-1]])
    rs_bar = u * (u - cc) + dn * (dn - cc)
    gk_bar = 0.5 * hl ** 2 - (2 * _LN2 - 1) * cc ** 2
    k = 0.34 / (1.34 + (w + 1) / (w - 1))
    yz = np.clip(ck.roll_var(overnight, w) + k * ck.roll_var(cc, w) + (1 - k) * ck.roll_mean(rs_bar, w), 0, None)
    return [np.sqrt(ck.roll_mean(hl ** 2 / (4.0 * _LN2), w)), np.sqrt(ck.roll_mean(np.clip(gk_bar, 0, None), w)),
            np.sqrt(ck.roll_mean(np.clip(rs_bar, 0, None), w)), np.sqrt(yz)]


@COLUMNS.register("vol_estimators", params=VolEstimatorsParams,
                  description="range-based volatility estimators, Amihud illiquidity and Roll spread over w bars",
                  outputs=_outputs, kinds=lambda p: ("ratio",) * 6,
                  warmup=lambda p: p.window, look="past")
def vol_estimators(bars: Bars, p: VolEstimatorsParams) -> np.ndarray:
    w, c = p.window, bars["close"]
    ret = np.diff(np.log(np.maximum(c, ck.EPS)), prepend=np.nan)
    dollar = np.maximum(bars["volume"], 0.0) * c
    amihud = ck.roll_mean(np.abs(ret) / np.where(dollar == 0, np.nan, dollar) * 1e6, w)
    spread = ck.roll_spread(np.diff(c, prepend=np.nan), w)
    return np.stack([_zero_nan(x) for x in (*_range_vols(bars, w), amihud, spread)], axis=1)
