"""PURPOSE: Add channels not derived from the coin's candles (funding rate, top-trader long / short ratio, a mask) to
    every bar of a contract artifact's base-frame windows, from data.binance.vision files (round X1, 2026-12-08).
TAGS: external channels, funding rate, long short ratio, top trader, derivatives data, derived artifact, no lookahead
PITFALLS: a bar's value is the last record known at the bar's CLOSE (funding: settled at or before it; metrics:
    stamped at least METRIC_LAG before it and at most METRIC_STALE before it), never later; the metrics start
    2021-11-01, so earlier bars have top_ls 0 and ext_ok 0 (the model must not read 0 as "balanced"); the scaling is
    fixed (no statistic of any split), so no fold leaks; rows, labels, coins and splits stay the source's.

Channels:

* ``fund_8h``: the last settled funding rate in basis points per 8 hours (a rate of a 4 h or 1 h interval is put on
  8 h), clipped at +-30 bp, divided by 10;
* ``top_ls``: log of the top-trader position long / short ratio (``sum_toptrader_long_short_ratio``), clipped at +-2;
* ``ext_ok``: 1 where ``top_ls`` is known, else 0.

The input files are ``fetch_vision.py``'s (``docs/audit/2026-12-08-external-features``): ``EXT/funding_<COIN>.parquet``
(``calc_time`` ms, ``last_funding_rate``, ``funding_interval_hours``) and ``EXT/metrics_<COIN>.parquet``
(``create_time``, ``sum_toptrader_long_short_ratio``). A coin without a file gets zeros in its channels.

Usage::

    python -m nig_timenet_torch.data.external_channels SRC DST --ext EXT_DIR
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data.derive import load_source, make_parser, print_record, require_one_frame, write_derived

__all__ = ["CHANNELS", "coin_series", "external_windows", "add_external_channels", "DERIVATION_JSON", "main"]

DERIVATION_JSON = "derivation_external_channels.json"
CHANNELS = ("fund_8h", "top_ls", "ext_ok")
FUND_CLIP_BP = 30.0
TOP_CLIP = 2.0
#: a metrics record is used only once it is this old at the bar's close (publication delay) ...
METRIC_LAG = pd.Timedelta("5min")
#: ... and no older than this (a gap in the 5-minute series leaves the bar unknown)
METRIC_STALE = pd.Timedelta("1h")


def coin_series(funding: pd.DataFrame | None, metrics: pd.DataFrame | None):
    """((times ns, fund_8h) , (times ns, top_ls)), each sorted by time and de-duplicated; None for a missing file."""
    fund = top = None
    if funding is not None and len(funding):
        t = pd.to_numeric(funding["calc_time"]).to_numpy(np.int64) * 1_000_000
        hours = (pd.to_numeric(funding["funding_interval_hours"]).to_numpy(np.float64)
                 if "funding_interval_hours" in funding else np.full(len(t), 8.0))
        hours = np.where(np.isfinite(hours) & (hours > 0), hours, 8.0)
        bp = pd.to_numeric(funding["last_funding_rate"]).to_numpy(np.float64) * 1e4 * 8.0 / hours
        v = np.clip(bp, -FUND_CLIP_BP, FUND_CLIP_BP) / 10.0
        fund = _sorted(t, v)
    if metrics is not None and len(metrics):
        t = pd.to_datetime(metrics["create_time"], utc=True).to_numpy("datetime64[ns]").astype(np.int64)
        r = pd.to_numeric(metrics["sum_toptrader_long_short_ratio"], errors="coerce").to_numpy(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.clip(np.log(r), -TOP_CLIP, TOP_CLIP)
        top = _sorted(t, np.where(r > 0, v, np.nan))
    return fund, top


def _sorted(t: np.ndarray, v: np.ndarray):
    keep = np.isfinite(v)
    t, v = t[keep], v[keep]
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    last = np.r_[t[1:] != t[:-1], True]          # a repeated stamp keeps its last record
    return t[last], v[last]


def _asof(series, at: np.ndarray, lag: int = 0, stale: int | None = None):
    """(value, known) of the last record stamped <= at - lag (and >= at - stale when given)."""
    if series is None or len(series[0]) == 0:
        return np.zeros(at.shape), np.zeros(at.shape, dtype=bool)
    t, v = series
    i = np.searchsorted(t, at - lag, side="right") - 1
    ok = i >= 0
    j = np.clip(i, 0, None)
    if stale is not None:
        ok &= t[j] >= at - stale
    return np.where(ok, v[j], 0.0), ok


def external_windows(fund, top, end_times: np.ndarray, base_tf: str, window: int) -> np.ndarray:
    """(n, window, 3) float32: the CHANNELS of each window bar, the window's last bar OPENING at ``end_times`` (int64
    ns, UTC). A bar's values are those known at its close (open + one bar)."""
    step = pd.Timedelta(base_tf).value
    end = np.asarray(end_times, dtype=np.int64)
    close = end[:, None] - (window - 1 - np.arange(window))[None, :] * step + step
    f, _ = _asof(fund, close)
    tv, tok = _asof(top, close, METRIC_LAG.value, METRIC_STALE.value)
    return np.stack([f, np.where(tok, tv, 0.0), tok.astype(np.float64)], axis=-1).astype(np.float32)


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.is_file() else None


def add_external_channels(src, dst, ext, *, overwrite: bool = False) -> dict:
    """Write ``dst``: the one-frame artifact ``src`` with ``CHANNELS`` appended to its base frame's windows, from the
    files in ``ext``. Returns the derivation record (also in ``dst``)."""
    t0 = time.monotonic()
    src, dst, ext = Path(src), Path(dst), Path(ext)
    man, ds = load_source(src)
    if set(CHANNELS) & set(ds["feature_order"]):
        raise ValueError(f"{src} already has external channels")
    require_one_frame(ds, src, "add the channels to a one-frame artifact")
    base_tf = ds["base_tf"]
    key = f"X_{base_tf}"
    x = np.asarray(ds[key])
    window = x.shape[1]
    ts = np.asarray(ds["last_candles"])[:, TS_COL].astype(np.int64)
    new = np.zeros((len(ts), window, len(CHANNELS)), dtype=np.float32)
    per_coin = {}
    for b in ds["asset_bounds"]:
        s, e, name = int(b["start"]), int(b["end"]), b["name"]
        fund, top = coin_series(_read(ext / f"funding_{name}.parquet"), _read(ext / f"metrics_{name}.parquet"))
        w = external_windows(fund, top, ts[s:e], base_tf, window)
        new[s:e] = w
        per_coin[name] = {"rows": e - s, "fund_file": fund is not None, "metrics_file": top is not None,
                          "last_bar_fund_nonzero": float((w[:, -1, 0] != 0).mean()) if e > s else 0.0,
                          "last_bar_top_known": float(w[:, -1, 2].mean()) if e > s else 0.0}
    ds = {**ds, key: np.concatenate([x, new.astype(x.dtype)], axis=-1),
          "feature_order": [*ds["feature_order"], *CHANNELS]}
    known = float(new[:, -1, 2].mean()) if len(new) else 0.0
    return write_derived(
        src, dst, man, ds, overwrite=overwrite, derivation_json=DERIVATION_JSON,
        producer=f"nig_timenet_torch.data.external_channels (+{len(CHANNELS)} channels on {man.data_fingerprint})",
        record={"added_channels": list(CHANNELS),
                "rules": {"fund_8h": f"last settled funding rate, bp per 8 h, clip +-{FUND_CLIP_BP:g}, / 10",
                          "top_ls": f"log top-trader position long/short ratio, clip +-{TOP_CLIP:g}; record stamped "
                                    f"<= bar close - {METRIC_LAG} and >= bar close - {METRIC_STALE}, else 0",
                          "ext_ok": "1 where top_ls is known"},
                "source": "data.binance.vision USD-M (fundingRate monthly, metrics daily)", "ext_dir": str(ext),
                "rows": int(len(ts)), "last_bar_top_known_share": known,
                "seconds": time.monotonic() - t0, "per_coin": per_coin})


def main(argv: list[str] | None = None) -> int:
    ap = make_parser("python -m nig_timenet_torch.data.external_channels", __doc__, cache=False, workers=False)
    ap.add_argument("--ext", required=True, help="folder of funding_<COIN>.parquet / metrics_<COIN>.parquet")
    a = ap.parse_args(argv)
    print_record(add_external_channels(a.src, a.dst, a.ext, overwrite=a.overwrite))
    return 0


if __name__ == "__main__":
    sys.exit(main())
