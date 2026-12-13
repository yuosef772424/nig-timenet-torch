"""indicator: one pandas_ta_classic indicator by name and parameters, through the existing indicator code.

PURPOSE:  Column `indicator`: a pandas_ta_classic method `name` with `value` (a length or a tuple), run through
          data.indicators._call_indicator; outputs and warmup from a probe run, kinds from FAMILY_KINDS.
TAGS:     column, indicator, pandas_ta_classic, rsi, natr, atr, macd, bbands, kinds table, family, past, component
PITFALLS: the output names are the library's (RSI_14, NATR_14, BBL_20_2.0 ...) found by one probe run on a synthetic
          frame (cached per name+value); a family missing from FAMILY_KINDS raises at resolve time: add a row there, do
          not guess; warmup is the probe's longest NaN prefix (a library that fills early values with 0 reports 0);
          indicators that need a volume or time index get a UTC DatetimeIndex from the bar open times.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.indicators import _call_indicator, synthetic_ohlcv
from nig_timenet_torch.data.store.columns import COLUMNS, KINDS, Bars
from nig_timenet_torch.data.ta_backend import ta_module

#: family -> kind of its outputs, or {output-name prefix: kind} (longest matching prefix wins; "" = the rest)
FAMILY_KINDS: dict = {
    "rsi": "osc_0_100", "stoch": "osc_0_100", "stochrsi": "osc_0_100", "mfi": "osc_0_100", "adx": "osc_0_100",
    "uo": "osc_0_100", "aroon": {"AROONOSC": "osc_signed", "": "osc_0_100"},
    "cci": "osc_signed", "cmo": "osc_signed", "cmf": "osc_signed", "ppo": "osc_signed", "roc": "osc_signed",
    "natr": "ratio", "rvol": "ratio",
    "atr": "price_level", "ema": "price_level", "sma": "price_level", "wma": "price_level", "dema": "price_level",
    "tema": "price_level", "hma": "price_level", "kama": "price_level", "donchian": "price_level",
    "macd": "price_level", "mom": "price_level", "ao": "price_level", "vwma": "price_level",
    "bbands": {"BBB": "ratio", "BBP": "osc_signed", "": "price_level"},
    "supertrend": {"SUPERTd": "flag", "": "price_level"},
    "obv": "volume", "efi": "volume",
}


@dataclass(frozen=True)
class IndicatorParams:
    name: str = "rsi"
    value: Any = 14

    def __post_init__(self):
        if isinstance(self.value, list):
            object.__setattr__(self, "value", tuple(self.value))


def _kind_of(name: str, output: str) -> str:
    if name not in FAMILY_KINDS:
        raise ValueError(f"indicator family {name!r} has no kind: add it to FAMILY_KINDS "
                         f"(known: {sorted(FAMILY_KINDS)})")
    rule = FAMILY_KINDS[name]
    if isinstance(rule, str):
        kind = rule
    else:
        prefixes = sorted((k for k in rule if output.startswith(k)), key=len, reverse=True)
        kind = rule[prefixes[0]]
    if kind not in KINDS:
        raise ValueError(f"indicator {name!r}: kind {kind!r} is not in KINDS")
    return kind


def _frame(cols: dict, ts: np.ndarray) -> pd.DataFrame:
    index = pd.to_datetime(ts, unit="ms", utc=True)
    index.name = "timestamp"
    return pd.DataFrame({c: np.asarray(cols[c], dtype=np.float64) for c in OHLCV_COLUMNS}, index=index)


def _run(name: str, value, df: pd.DataFrame) -> pd.DataFrame:
    """The indicator's own columns (the bars' columns left out) on frame `df`."""
    ta_module()   # importing registers the DataFrame.ta accessor
    _call_indicator(df, name, [value])
    return df.drop(columns=list(OHLCV_COLUMNS))


@lru_cache(maxsize=256)
def _probe(name: str, value_repr: str, value) -> tuple[tuple[str, ...], int]:
    """(output names, warmup) from one run on a synthetic frame; the value is part of the cache key."""
    syn = synthetic_ohlcv(400)
    res = _run(name, value, syn)
    if res.shape[1] == 0:
        raise ValueError(f"indicator {name!r} (value {value!r}) produced no column")
    valid = res.notna().to_numpy().all(axis=1)
    return tuple(res.columns), int(np.argmax(valid)) if valid.any() else len(res)


def _info(p: IndicatorParams) -> tuple[tuple[str, ...], int]:
    return _probe(p.name, repr(p.value), p.value)


@COLUMNS.register("indicator", params=IndicatorParams, description="one pandas_ta_classic indicator by name and value",
                  outputs=lambda p: _info(p)[0], kinds=lambda p: tuple(_kind_of(p.name, o) for o in _info(p)[0]),
                  warmup=lambda p: _info(p)[1], look="past")
def indicator(bars: Bars, p: IndicatorParams) -> np.ndarray:
    res = _run(p.name, p.value, _frame(bars, bars.ts))
    return res.to_numpy(dtype=np.float64)
