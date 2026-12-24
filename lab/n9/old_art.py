"""Round N9 (docs/audit/2026-12-24-n9/PREREGISTERED.md): the lost 535-coin artifact of November built again from its
own candles, and two copies of it whose close label is the market's next move.
``python lab/n9/old_art.py CANDLES OUT``: OUT/art_r (own close, 8 h: the old target), OUT/art_m2, OUT/art_m18 (the
market's move over 2 and 18 bars of 4 h: 8 hours and 3 days). Only the close label differs; high and low stay."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.data_io.artifact_writer import write_artifact

W, H, FIRST, TOP = 32, 2, pd.Timestamp("2020-01-01", tz="UTC"), 100
BAR = pd.Timedelta("4h")


def grid(folder: Path) -> dict[str, pd.DataFrame]:
    """high / low / close on one regular 4 h grid (time x coin)."""
    got = {f.name.split("_")[0]: pd.read_parquet(f, columns=["high", "low", "close"])
           for f in sorted(folder.glob("*.parquet"))}
    out = {}
    for k in ("high", "low", "close"):
        p = pd.DataFrame({c: d[k][~d.index.duplicated()] for c, d in got.items()})
        out[k] = p.reindex(pd.date_range(FIRST, p.index.max(), freq=BAR))
    return out


def market_move(close: pd.DataFrame, bars: int, top: int = TOP) -> pd.Series:
    """log(1 + the mean simple return of the next ``bars`` bars) over the ``top`` coins listed longest at that time."""
    age = close.notna().cumsum().where(close.notna())
    held = age.rank(axis=1, ascending=False, method="first") <= top
    ret = (close.shift(-bars) / close - 1).where(held)
    return np.log1p(ret.mean(axis=1))                              # one coin is enough: the folds must start as R's do


def build(g: dict[str, pd.DataFrame], label: int | None) -> dict:
    """``label``: None = the coin's own close after H bars; n = the market's move over n bars."""
    c = g["close"]
    prev = c.shift(1)
    x = np.stack([np.log(g[k] / prev).to_numpy(np.float32) for k in ("high", "low", "close")], axis=2)
    span = H if label is None else label
    mkt = None if label is None else market_move(c, label).to_numpy()
    ts = c.index.as_unit("ns").asi8.astype(np.float64)
    xs, last, y, bounds, pos = [], [], [], [], 0
    fut = {"high": g["high"].rolling(H).max().shift(-H).to_numpy(),
           "low": g["low"].rolling(H).min().shift(-H).to_numpy(), "close": c.shift(-H).to_numpy()}
    p = {k: g[k].to_numpy() for k in g}
    for j, name in enumerate(c.columns):
        ok = np.isfinite(x[:, j]).all(axis=1)
        whole = np.convolve(ok, np.ones(W, int))[:len(ok)] == W
        whole &= np.isfinite(fut["close"][:, j]) & np.isfinite(fut["high"][:, j]) & np.isfinite(fut["low"][:, j])
        if mkt is not None:
            whole &= np.isfinite(mkt)
        r = np.flatnonzero(whole)
        if not len(r):
            continue
        xs.append(np.lib.stride_tricks.sliding_window_view(x[:, j], W, axis=0)[r - W + 1].transpose(0, 2, 1))
        own = {k: np.clip(np.log(fut[k][r, j] / p["close"][r, j]), -1, 1) for k in fut}
        if mkt is not None:
            own["close"] = np.clip(mkt[r], -1, 1)
        last.append(np.column_stack([p["high"][r, j], p["low"][r, j], p["close"][r, j], ts[r],
                                     p["close"][r, j] * np.exp(own["close"]), fut["low"][r, j], fut["high"][r, j]]))
        y.append(np.column_stack([own["high"], own["low"], own["close"], fut["high"][r, j] > p["high"][r, j],
                                  fut["low"][r, j] > p["low"][r, j], own["close"] > 0]).astype(np.float32))
        bounds.append({"name": name, "start": pos, "end": pos + len(r)})
        pos += len(r)
    last, y = np.concatenate(last), np.concatenate(y)
    d = {"base_params": np.tile(np.float32([0, 1]), (pos, 1)), "last_candles": last, "mode": "direction_robust",
         "scaler_type": "robust", "feature_order": ["high", "low", "close"], "timeframes": ["4h"],
         "targets": ["high_class", "high_reg", "low_class", "low_reg", "close_class", "close_reg"],
         "price_targets": ["high", "low", "close"], "asset_bounds": bounds, "base_tf": "4h", "window_sizes": {"4h": W},
         "stride": 1, "forecast_horizon": span, "reg_target_mode": "return", "reg_target_scale": 1.0,
         "price_norm_mode": "logret_std", "price_norm_state": "unfitted", "skipped_assets": {},
         "X_4h": np.concatenate(xs)}
    for i, k in enumerate(("high", "low", "close")):
        d[f"y_{k}_class"], d[f"y_{k}_reg"] = y[:, i + 3], y[:, i]
    return d


def main() -> None:
    g, out = grid(Path(sys.argv[1])), Path(sys.argv[2])
    for name, label in (("art_r", None), ("art_m2", 2), ("art_m18", 18)):
        d = build(g, label)
        m = write_artifact(d, out / name, source_commit="0" * 40, producer="lab/n9/old_art.py", overwrite=True)
        e = m["export"]
        print(name, e["rows"], "rows", len(e["coins"]), "coins to", e["max_window_time"], e["data_sha256"][:12],
              flush=True)


if __name__ == "__main__":
    main()
