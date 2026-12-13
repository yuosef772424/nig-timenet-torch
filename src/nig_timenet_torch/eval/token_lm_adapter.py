"""Token-LM adapter: the lab's saved predictions (``lab_runs/<run>/fold_*/preds.parquet``) -> the battery's tidy table

PURPOSE: Turns the DeepSeek-style token language models of the lab (next-bar return, relative-move and policy heads)
    into the battery table; the realised returns come from 1 h candles cut to 4 h bars the way the lab cuts them.
TAGS: token lm, lab runs, battery adapter, preds parquet, fold pooling, relative target, policy head, deepseek
PITFALLS: preds.parquet holds NO label: y_ret is rebuilt from the candles (a missing candle file raises); ``time`` is
    the bar CLOSE (decision time), the label is close(t + h bars) / close(t) - 1; p_dir is the Gaussian P(mu > 0)
    from mu / sd (the lab saved no class probability); a 'z' / 'z5' run predicts a move against the other coins in
    units of their dispersion, so its mu / sd are scaled by the TRAILING cross-sectional dispersion (causal) and its
    y_ret is centred by the timestamp's mean (relative=True); a 'policy' run (long / flat / short) has mu = (p_long -
    p_short) * trailing 42-bar vol, a score and not a forecast; hold h > 1 scales a 1-bar mu by h and sd by sqrt(h)
    (an iid reading, NOT a forecast); pooled folds are 180-day windows with gaps, VAL = the first folds, TEST = the
    later ones (no model is refitted), so the VAL thresholds are applied to later, other-model folds.
SOURCE: new (owner 2026-12-12: battery reports for the lab's DeepSeek runs); conventions from lab/data.py and lab/run.py

Run kinds (``run_kind(name)`` reads them from the run folder name): ``return`` (toklm_v3*: mu / sd of the next bar's
log return, ``toklm_v3_scale_coin`` / ``_trail`` already multiplied back to return units by the lab), ``z`` (tokpanel*:
next bar's z), ``z5`` (tokh5*: the next 5 bars' relative move), ``policy`` (tokrl*: p_short / p_flat / p_long).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["BAR", "bars_4h", "price_panel", "run_kind", "load_run", "run_battery_table", "split_folds"]

BAR = pd.Timedelta(hours=4)
VOL_BARS = 42           # the trailing window (bars) of the volatility scale of a policy run
DISP_BARS = 5           # the past bars of the dispersion scale of a 'z5' run
KINDS = ("return", "z", "z5", "policy")      # the keys of _KIND_SPEC


def bars_4h(path) -> pd.DataFrame:
    """One coin's 1 h candles -> 4 h closes indexed by the bar's CLOSE time (the lab's convention: epoch-aligned bars,
    a bar needs all four candles)."""
    d = pd.read_parquet(path, columns=["timestamp", "close"])
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_localize(None)
    g = d.set_index("timestamp").sort_index().resample("4h", origin="epoch", label="left", closed="left")["close"]
    b = pd.DataFrame({"close": g.last(), "n": g.count()})
    b = b[b["n"] == 4].drop(columns="n")
    b.index = b.index + BAR
    return b


def price_panel(raw_dir, coins=None) -> pd.DataFrame:
    """Long panel (time, coin, close) of every ``*USDT.parquet`` in ``raw_dir`` (or only ``coins``)."""
    files = sorted(Path(raw_dir).glob("*USDT.parquet"))
    if coins is not None:
        want = set(coins)
        files = [f for f in files if f.stem in want]
        if len(files) != len(want):
            raise FileNotFoundError(f"no candle file for {sorted(want - {f.stem for f in files})}")
    if not files:
        raise FileNotFoundError(f"no *USDT.parquet in {raw_dir}")
    parts = [bars_4h(f).assign(coin=f.stem).rename_axis("time").reset_index() for f in files]
    return pd.concat(parts, ignore_index=True)


def run_kind(name: str) -> str:
    """The kind of a run folder by its name (``toklm_v3_seed0`` -> return, ``tokpanel_z_w32_seed0`` -> z, ...)."""
    n = Path(name).name
    for prefix, kind in (("tokrl", "policy"), ("tokh5", "z5"), ("tokpanel", "z"), ("toklm", "return")):
        if n.startswith(prefix):
            return kind
    raise ValueError(f"unknown lab run {n!r}: expected a name starting with tokrl / tokh5 / tokpanel / toklm")


def load_run(run_dir) -> pd.DataFrame:
    """All folds of a run: the saved columns plus ``fold`` (the number in ``fold_<n>``), sorted by fold, coin, time."""
    folds = sorted(Path(run_dir).glob("fold_*/preds.parquet"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not folds:
        raise FileNotFoundError(f"no fold_*/preds.parquet under {run_dir}")
    parts = [pd.read_parquet(p).assign(fold=int(p.parent.name.split("_")[1])) for p in folds]
    d = pd.concat(parts, ignore_index=True)
    d["time"] = pd.to_datetime(d["time"])
    return d.sort_values(["fold", "coin", "time"], ignore_index=True)


def _lr1(p: pd.DataFrame) -> pd.Series:
    return p.groupby("coin")["close"].transform(lambda c: np.log(c).diff())


def _scale_one(p: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=p.index)


def _scale_vol(p: pd.DataFrame) -> pd.Series:
    """The coin's trailing 42-bar volatility of 4 h log returns (policy runs)."""
    return _lr1(p).groupby(p["coin"]).transform(lambda r: r.rolling(VOL_BARS, min_periods=VOL_BARS // 2).std())


def _scale_disp1(p: pd.DataFrame) -> pd.Series:
    """The cross-sectional std of the last bar's log returns at the same time (z runs)."""
    return _lr1(p).groupby(p["time"]).transform("std")


def _scale_disp5(p: pd.DataFrame) -> pd.Series:
    """The cross-sectional std of the last 5 bars' log returns at the same time (z5 runs)."""
    past = p.groupby("coin")["close"].transform(lambda c: np.log(c).diff(DISP_BARS))
    return past.groupby(p["time"]).transform("std")


def _head_gauss(t: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, pd.Series, pd.Series]:
    for c in ("mu", "sd"):
        if c not in cols:
            raise ValueError(f"a run with a mu / sd head needs the column {c!r}")
    mu, sigma = t["mu"] * t["scale"], t["sd"] * t["scale"]
    z = mu / sigma.where(sigma > 0)
    return mu, sigma, z.map(lambda v: 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) if np.isfinite(v) else 0.5)


def _head_policy(t: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, pd.Series, pd.Series]:
    for c in ("p_short", "p_long"):
        if c not in cols:
            raise ValueError(f"a policy run needs the column {c!r}")
    both = (t["p_long"] + t["p_short"]).where(lambda s: s > 0)
    return (t["p_long"] - t["p_short"]) * t["scale"], t["scale"], (t["p_long"] / both).fillna(0.5)


#: kind -> (scale of mu / sd per row, head reader, label centred by timestamp, source of p_dir)
_KIND_SPEC = {
    "return": (_scale_one, _head_gauss, False, "gaussian from mu / sigma"),
    "z": (_scale_disp1, _head_gauss, True, "gaussian from mu / sigma"),
    "z5": (_scale_disp5, _head_gauss, True, "gaussian from mu / sigma"),
    "policy": (_scale_vol, _head_policy, True, "p_long / (p_long + p_short)"),
}


def run_battery_table(preds: pd.DataFrame, prices: pd.DataFrame, kind: str, *, hold: int = 1) -> pd.DataFrame:
    """The battery table of a run's pooled predictions. ``hold`` bars are the label horizon (y_ret = close(t + hold) /
    close(t) - 1; mu scaled by hold, sd by sqrt(hold) for hold > 1). Rows without a label or a scale are dropped."""
    if kind not in _KIND_SPEC:
        raise ValueError(f"unknown kind {kind!r}: one of {KINDS}")
    if hold < 1:
        raise ValueError("hold must be >= 1 bar")
    scale_fn, head_fn, relative, p_dir_source = _KIND_SPEC[kind]
    p = prices.sort_values(["coin", "time"]).reset_index(drop=True)
    g = p.groupby("coin")["close"]
    p["y_ret"] = g.shift(-hold) / p["close"] - 1.0
    p["last_ret"] = p["close"] / g.shift(1) - 1.0
    p["scale"] = scale_fn(p)
    cols = list(preds.columns.drop(["time", "coin"]))
    t = preds.merge(p, on=["time", "coin"], how="left", validate="one_to_one")
    if t["close"].isna().any():
        raise ValueError(f"{int(t['close'].isna().sum())} prediction rows have no candle at their time")
    mu, sigma, p_dir = head_fn(t, cols)
    if hold > 1:
        mu, sigma = mu * hold, sigma * math.sqrt(hold)
    y = t["y_ret"]
    if relative:      # the model sees a move against the other coins
        y = y - y.groupby(t["time"]).transform("mean")
    out = pd.DataFrame({"step": np.ones(len(t), dtype=np.int64), "mu": mu, "sigma": sigma, "p_dir": p_dir, "y_ret": y,
                        "dir_true": np.where(y.notna(), np.sign(y.fillna(0.0)), 0).astype(np.int64),
                        "last_ret": t["last_ret"], "coin": t["coin"].astype(str), "end_time": t["time"],
                        "last_close": t["close"], "fold": t["fold"].to_numpy()})
    ok = out[["mu", "sigma", "y_ret", "last_ret"]].notna().all(axis=1) & (out["sigma"] > 0)
    out = out[ok].reset_index(drop=True)
    out.attrs.update(p_dir_source=p_dir_source, kind=kind, hold=hold)
    return out


def split_folds(table: pd.DataFrame, n_val: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(VAL, TEST) = the first ``n_val`` folds and the rest, in time order (the folds are disjoint 180-day windows)."""
    folds = sorted(table["fold"].unique())
    if len(folds) <= n_val:
        raise ValueError(f"{len(folds)} folds cannot make a VAL of {n_val} and a TEST")
    val = table[table["fold"].isin(folds[:n_val])].drop(columns="fold").reset_index(drop=True)
    test = table[~table["fold"].isin(folds[:n_val])].drop(columns="fold").reset_index(drop=True)
    for t in (val, test):
        t.attrs.update(table.attrs)
    return val, test
