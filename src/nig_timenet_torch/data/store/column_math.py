"""column_math: runs one of the old custom feature families on a coin's bars (the shared helper of the family columns).

PURPOSE:  `run_family(family, bars, outputs, **settings)` runs a registered old family (data.custom_basic /
          custom_advanced) on a `Bars` and returns the asked columns as (n, k); `time_features`; `frame_of(bars)`.
TAGS:     column math, custom families, wrapper, pandas, parity, family columns, shared helper
PITFALLS: a plain module (not a component): every module in columns/ must register; the families are pandas code and
          fill their warm-up with neutral values, so a column declares a warmup and the engine NaNs those rows; the
          families run on the coin's own bars only (past-only, checked by the leakage test); a missing output raises.
"""

import numpy as np
import pandas as pd

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data import custom_features  # noqa: F401  (importing registers the families)
from nig_timenet_torch.data.context import (
    add_breadth,
    add_market_context,
    add_orth,
    add_rank,
    build_breadth,
    build_orth,
    build_rank,
    market_return_frame,
)
from nig_timenet_torch.data.custom_registry import CUSTOM_FEATURES
from nig_timenet_torch.data.custom_registry import Bars as FamilyBars
from nig_timenet_torch.data.settings import (
    CustomFeatureSettings,
    FeatureSettings,
    ScalingSettings,
    WindowSettings,
)
from nig_timenet_torch.data.store.columns import Bars

__all__ = ["run_family", "frame_of", "time_features", "DAY_MS", "run_market", "run_cross"]

DAY_MS = 86_400_000
_EPOCH_DOW = 3          # 1970-01-01 was a Thursday; pandas counts Monday as 0


def frame_of(bars: Bars) -> pd.DataFrame:
    """OHLCV of the bars on a UTC DatetimeIndex of the bar open times (what the old families read)."""
    index = pd.to_datetime(bars.ts, unit="ms", utc=True)
    index.name = "timestamp"
    return pd.DataFrame({c: bars[c] for c in OHLCV_COLUMNS}, index=index)


def run_family(family: str, bars: Bars, outputs: tuple[str, ...], **settings) -> np.ndarray:
    """The columns `outputs` of the old family `family`, run with CustomFeatureSettings(**settings): (n, k)."""
    fam = FamilyBars(frame_of(bars), ())
    CUSTOM_FEATURES.get(family)(fam, CustomFeatureSettings(**settings))
    missing = [o for o in outputs if o not in fam.df.columns]
    if missing:
        raise ValueError(f"family {family!r} did not produce {missing}; it made {list(fam.df.columns)}")
    return fam.df[list(outputs)].to_numpy(dtype=np.float64)


def time_features(ts: np.ndarray, hour: bool) -> np.ndarray:
    """[hour_sin, hour_cos,] dow_sin, dow_cos of the bar open times (the old `calendar` family's formulas)."""
    ts = np.asarray(ts, dtype=np.int64)
    day = ts // DAY_MS
    dow = (day + _EPOCH_DOW) % 7
    cols = []
    if hour:
        h = (ts % DAY_MS) / 3_600_000.0
        cols += [np.sin(2 * np.pi * h / 24.0), np.cos(2 * np.pi * h / 24.0)]
    cols += [np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)]
    return np.stack(cols, axis=1)


def _panel_data(panel: dict) -> tuple[str, dict]:
    """(frame name, {coin: {frame: OHLCV frame}}) in the structure the old cross-asset builders read."""
    tf = next(iter(panel.values())).frame
    return tf, {coin: {tf: frame_of(b)} for coin, b in panel.items()}


def run_market(panel: dict, reference: str, market: dict, outputs: tuple[str, ...]) -> dict:
    """{coin: (n, k)} of the MKT_* columns `outputs` against the reference coin (zeros for the reference itself and
    when the reference is not in the panel), through data.context.market_return_frame / add_market_context."""
    tf, data = _panel_data(panel)
    f = cfg.from_dict(FeatureSettings, {"market": {"reference_symbol": reference, **market}})
    ref = {tf: market_return_frame(data[reference][tf], f)} if reference in data else None
    return {coin: add_market_context({tf: d[tf]}, ref, coin == reference, f)[tf][list(outputs)].to_numpy(np.float64)
            for coin, d in data.items()}


def _breadth(data: dict, tf: str, o: dict) -> tuple:
    f = cfg.from_dict(FeatureSettings, {"breadth": {"enabled": True, **o}})
    shared = build_breadth(data, f, (tf,))
    return f, {coin: shared for coin in data}, add_breadth


def _rank(data: dict, tf: str, o: dict) -> tuple:
    f = cfg.from_dict(FeatureSettings, {"momentum_rank": {"enabled": True, **o}})
    return f, build_rank(data, f, (tf,)), add_rank


def _orth(data: dict, tf: str, o: dict) -> tuple:
    f = cfg.from_dict(FeatureSettings, {"orth_natr": {"enabled": True, **o["orth"]}})
    w = cfg.from_dict(WindowSettings, {"tf_order": [tf], "window_sizes": {tf: o["norm_window"]}})
    s = cfg.from_dict(ScalingSettings, {"clip_abs": o["clip"], "eps": o["eps"]})
    return f, build_orth(data, f, w, s), add_orth


CROSS = {"breadth": _breadth, "rank": _rank, "orth": _orth}


def run_cross(panel: dict, kind: str, o: dict, outputs: tuple[str, ...]) -> dict:
    """{coin: (n, k)} of the breadth / rank / orth columns `outputs` (`kind` in CROSS; `o` holds the family's settings)
    through data.context.build_* / add_* (neutral values where a coin has no information)."""
    tf, data = _panel_data(panel)
    f, built, adder = CROSS[kind](data, tf, o)
    return {coin: adder({tf: d[tf]}, (built or {}).get(coin), f)[tf][list(outputs)].to_numpy(np.float64)
            for coin, d in data.items()}
