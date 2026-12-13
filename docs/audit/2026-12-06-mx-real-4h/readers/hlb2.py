"""Round HLB2 (PREREGISTERED.md "Round HLB2"): the range head against causal baselines from the 1 h candles.
Bars end at the decision close t (4 candles opening t-4h .. t-1h; P0 = close of the candle opening t-1h; the previous
close is the previous bar's close). B2 as hlb.py; B3 = (high - low) / P0 of the bar ending at t; B4 = mean true range
of the last 14 bars / P0; B5 = EWMA (half-life 6 bars, adjust) of (high - low) / close over the 4 h bar series.
R is checked against the candles (the 4 candles opening t .. t+3h). A NAME with "printed" is not judged.
Usage: hlb2.py NAME FOLDS OUT [OUT ...]   (FOLDS: "all" or a comma list such as fold_000,fold_001)"""
import os
import sys

import numpy as np
import pandas as pd
from hlb import KEY, baselines, cs_rank_corr, frame, tline
from runs import runs_and_folds

RAW = os.environ.get("RAW_1H", "/content/band/raw_1h")
H = pd.Timedelta(hours=1)
BASE = ["B2", "B3", "B4", "B5"]


def candle_bars(coin):
    """4 h bar table of one coin indexed by decision close t: B3, B4, B5, Rc (candle range after t / P0)."""
    path = next(p for p in (f"{RAW}/{coin}.parquet", f"{RAW}/{coin}USDT.parquet") if os.path.exists(p))
    c = pd.read_parquet(path)
    c["timestamp"] = pd.to_datetime(c["timestamp"]).dt.tz_localize(None)
    c = c.set_index("timestamp")[["high", "low", "close"]].astype(float)
    c = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq="1h"))
    hi, lo = c["high"].rolling(4).max(), c["low"].rolling(4).min()
    b = pd.DataFrame({"hi": hi.shift(1, freq="1h"), "lo": lo.shift(1, freq="1h"),
                      "p0": c["close"].shift(1, freq="1h")})          # label t = open of the last candle + 1 h
    b = b[b.index.hour % 4 == 0]
    prev = b["p0"].shift(1, freq="4h")
    b["prev"] = prev.reindex(b.index)
    tr = np.maximum(b["hi"], b["prev"]) - np.minimum(b["lo"], b["prev"])
    out = pd.DataFrame(index=b.index)
    out["B3"] = (b["hi"] - b["lo"]) / b["p0"]
    out["B4"] = tr.rolling(14).mean() / b["p0"]
    out["B5"] = out["B3"].ewm(halflife=6, adjust=True).mean()
    fh = c["high"][::-1].rolling(4).max()[::-1]                         # the 4 candles opening at t .. t+3h
    fl = c["low"][::-1].rolling(4).min()[::-1]
    out["Rc"] = ((fh - fl).reindex(out.index)) / b["p0"]
    out["coin"] = coin
    return out.rename_axis("time").reset_index()


def main(name, folds_arg, *outs):
    runs, folds = runs_and_folds(*outs)
    if folds_arg != "all":
        folds = [f for f in folds if f in folds_arg.split(",")]
    bars, parts = {}, []
    for fold in folds:
        fr = [frame(f"{o}/{fold}_seed_{x}") for o, x in runs]
        idx = fr[0].index
        j = fr[0][["fut_high", "fut_low"]].copy()
        for c in ("pred_high", "pred_low"):
            j[c] = np.mean([f[c].reindex(idx).to_numpy(float) for f in fr], axis=0)
        j = j.reset_index()
        j["R_hat"] = j["pred_high"].abs() + j["pred_low"].abs()
        j["R"] = j["fut_high"].abs() + j["fut_low"].abs()
        _, j["B2"] = baselines(j)
        for coin in j["coin"].unique():
            if coin not in bars:
                bars[coin] = candle_bars(coin)
        j = j.merge(pd.concat([bars[c] for c in j["coin"].unique()]), on=KEY, how="left")
        j["fold"] = fold
        parts.append(j)
        print(f"== {fold}: seeds {len(runs)}, rows {len(j)}, timestamps {j['time'].nunique()}, NaN share R_hat "
              f"{j['R_hat'].isna().mean():.3f} B2 {j['B2'].isna().mean():.3f} B3 {j['B3'].isna().mean():.3f} "
              f"B4 {j['B4'].isna().mean():.3f} B5 {j['B5'].isna().mean():.3f} "
              f"Rc {j['Rc'].isna().mean():.3f}", flush=True)
    d = pd.concat(parts, ignore_index=True)
    print(f"== {name}: {len(runs)} seeds, folds {folds}", flush=True)
    ok = d["Rc"].notna()
    diff = (d["Rc"] - d["R"]).abs()
    print(f"  check R from candles vs |fut_high| + |fut_low|: rows compared {int(ok.sum())} of {len(d)}, share within "
          f"1e-6 {np.mean(diff[ok] <= 1e-6):.4f}, max abs diff {diff[ok].max():.2e}", flush=True)
    v = d.dropna(subset=["R_hat", "R", *BASE]).reset_index(drop=True)
    print(f"  rows with all of R_hat, R, B2..B5: {len(v)} of {len(d)}", flush=True)
    cols = ["R", "R_hat", *BASE]
    rc = cs_rank_corr(v, cols)
    print("1. per-timestamp cross-sectional rank IC with R (t = mean / std * sqrt(n_timestamps / 5))", flush=True)
    ic = {k: tline(k, rc[("R", k)]) for k in ["R_hat", *BASE]}
    best = max(BASE, key=lambda k: ic[k])
    z = rc[("R", best)], rc[("R_hat", best)], rc[("R", "R_hat")]
    part = (z[2] - z[0] * z[1]) / np.sqrt((1 - z[0] ** 2) * (1 - z[1] ** 2))
    print(f"2. partial rank IC of R_hat with R given {best} (the best baseline by IC)", flush=True)
    pic = tline("partial", part)
    print("3. time-series rank IC per coin: R_hat / B4 with R / B4", flush=True)
    ts = {}
    for coin, g in v.groupby("coin"):
        ts[coin] = g["R_hat"].div(g["B4"]).corr(g["R"].div(g["B4"]), method="spearman")
        print(f"  {coin:<10s} {ts[coin]:+.4f}  rows {len(g)}", flush=True)
    print(f"  mean over {len(ts)} coins {np.nanmean(list(ts.values())):+.4f}", flush=True)
    print("4. verdict", flush=True)
    if "printed" in name:
        print("  printed only", flush=True)
        return
    top = max(ic[k] for k in BASE)
    if ic["R_hat"] >= top + 0.03 and pic >= 0.03:
        out = "MODEL ADDS"
    elif top >= ic["R_hat"] + 0.03:
        out = "BASELINE BETTER"
    else:
        out = "SAME"
    print(f"  {out}  (IC R_hat {ic['R_hat']:+.4f}, max baseline {top:+.4f} [{best}], partial {pic:+.4f})", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
