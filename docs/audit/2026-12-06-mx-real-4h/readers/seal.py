"""Round SEAL (PREREGISTERED.md "Round SEAL"): the one read of the sealed period (2026-10-01 onward) by the frozen
production ensemble the bot loads, through the bot's own chain (futures klines -> trade.signals.complete_bars ->
data.build.build_live -> seed-mean margin / difficulty). Two checks are printed first; if one fails the reader stops
before computing any sealed number.
Row time here = the decision close (tau + 4 h for the bar that opens at tau), as the readers' panel frames.
Usage: seal.py MODEL_DIR CACHE_DIR FUND_DIR FOLD7_OUT PROD_OUT [SZR]"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from books_side import sides
from e5_long import day_capital, show, stats
from edge import fwd
from forest_merges import centred
from funding_book import rates
from live_parity import saved_rows
from read_r5 import load
from runs import runs_and_folds

from nig_timenet_torch.data.build import build_live
from nig_timenet_torch.data.sources import frames_loader
from nig_timenet_torch.trade.signals import CandleCache, Ensemble, complete_bars, ensemble_rows

K, BAR = 5, pd.Timedelta("4h")
SEAL = pd.Timestamp("2026-10-01 00:00")          # tau >= SEAL: decision close >= SEAL + 4 h
OVERLAP = (pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-26"))
HISTORY = 13000                                  # 1 h bars: 365-day anchor + windows before 2026-09-01
FUNDING_API = "https://fapi.binance.com/fapi/v1/fundingRate"


def closes(frames):
    """Close at each decision time X (the close of the 1 h candle that opens at X - 1 h), per coin: (time x coin)."""
    out = {c: pd.Series(f["close"].to_numpy(float), index=f.index.tz_convert(None) + pd.Timedelta("1h"))
           for c, f in frames.items()}
    return pd.DataFrame(out)


def forward(cl, rows):
    """close(t + 20 h) / close(t) - 1 per row (NaN without the future close)."""
    t = rows["time"].to_numpy()
    c0 = cl.stack().reindex(pd.MultiIndex.from_arrays([t, rows["coin"]])).to_numpy()
    c5 = cl.stack().reindex(pd.MultiIndex.from_arrays([t + K * BAR, rows["coin"]])).to_numpy()
    c1d = cl.stack().reindex(pd.MultiIndex.from_arrays([t - 6 * BAR, rows["coin"]])).to_numpy()
    return c5 / c0 - 1.0, c0 / c1d - 1.0


def api_funding(coins, start, dest: Path):
    """Funding settlements since ``start`` from the futures API, written as fetch_vision's files."""
    dest.mkdir(parents=True, exist_ok=True)
    for c in coins:
        rows, t0 = [], int(start.value // 10**6)
        while True:
            r = requests.get(FUNDING_API, params={"symbol": c, "startTime": t0, "limit": 1000}, timeout=20)
            r.raise_for_status()
            b = r.json()
            rows += b
            if len(b) < 1000:
                break
            t0 = int(b[-1]["fundingTime"]) + 1
            time.sleep(0.2)
        out = pd.DataFrame({"calc_time": [int(x["fundingTime"]) for x in rows],
                            "last_funding_rate": [float(x["fundingRate"]) for x in rows]})
        out.to_parquet(dest / f"funding_{c}.parquet")


def funding_5(fund_dir, rows):
    grid = pd.date_range(rows["time"].min(), rows["time"].max() + K * BAR, freq="4h")
    f = rates(fund_dir, sorted(rows["coin"].unique()), grid)
    f5 = f[::-1].rolling(K, min_periods=1).sum()[::-1]
    return f5.stack().reindex(pd.MultiIndex.from_frame(rows[["time", "coin"]])).fillna(0.0).to_numpy()


def main(model_dir, cache_dir, fund_dir, fold7_out, prod_out, szr=""):
    ens = Ensemble.load(model_dir)
    s = ens.settings
    frames, errors = CandleCache(cache_dir, history_bars=HISTORY).update(ens.coins, s.source.interval)
    if errors:
        sys.exit(f"candle errors: {errors}")
    frames = {c: complete_bars(f, s.source.interval, s.windows.tf_order[0]) for c, f in frames.items()}
    newest = max(f.index.max() for f in frames.values())
    last_n = int((newest - pd.Timestamp("2026-08-25", tz="UTC")) / BAR) + 2
    ds = build_live(s, frames_loader(frames, s.source), ens.coins, last_n=last_n)
    rows = ensemble_rows(ens, ds)
    rows["tau"] = pd.to_datetime(rows["time"]).dt.tz_localize(None) if pd.to_datetime(rows["time"]).dt.tz is not None \
        else pd.to_datetime(rows["time"])
    rows["time"] = rows["tau"] + BAR
    cl = closes(frames)
    rows["fwd"], rows["ret_1d"] = forward(cl, rows)
    print(f"== rows {len(rows)} from {rows['time'].min()} to {rows['time'].max()}, candles to {newest}", flush=True)

    # check 1: the forward return against edge.fwd of fold 7's panel frames on the overlap
    runs, folds = runs_and_folds(fold7_out)
    j = load(f"{fold7_out}/{folds[-1]}_seed_{runs[0][1]}")
    j = j[(j["time"] >= OVERLAP[0]) & (j["time"] < OVERLAP[1])].reset_index(drop=True)
    j["f"] = fwd(j, K)
    mine = rows.set_index(["time", "coin"])["fwd"].reindex(pd.MultiIndex.from_frame(j[["time", "coin"]])).to_numpy()
    ok1 = np.isfinite(j["f"].to_numpy()) & np.isfinite(mine)
    d1 = float(np.max(np.abs(mine[ok1] - j["f"].to_numpy()[ok1]))) if ok1.any() else np.inf
    print(f"check 1 (forward return vs fold-7 edge.fwd, {int(ok1.sum())} rows): max |diff| {d1:.2e}", flush=True)

    # check 2: the prod model's margins from the API candles against its saved stub test table
    seeds = [int(x.split("_")[1]) for x in ens.spec["seeds"]]
    ref = saved_rows(Path(prod_out), 0, seeds)
    ref["tau"] = pd.to_datetime(ref["time"]).dt.tz_localize(None) if pd.to_datetime(ref["time"]).dt.tz is not None \
        else pd.to_datetime(ref["time"])
    both = ref.merge(rows, on=["tau", "coin"], suffixes=("_saved", ""))
    d2 = float((both["margin"] - both["margin_saved"]).abs().max()) if len(both) else np.inf
    print(f"check 2 (prod margins, API candles vs saved stub, {len(both)} rows): max |diff| {d2:.2e}", flush=True)
    if not (d1 < 1e-6 and d2 < 1e-4):
        sys.exit("a check failed: no sealed number is computed")

    # the sealed rows
    seal = rows[(rows["tau"] >= SEAL) & np.isfinite(rows["fwd"])].reset_index(drop=True)
    api_dir = Path(fund_dir).parent / "api"
    api_funding(ens.coins, SEAL - pd.Timedelta("1D"), api_dir)
    f_api = funding_5(api_dir, seal)
    f_files = funding_5(fund_dir, seal)
    nov = (seal["time"] < pd.Timestamp("2026-11-25")).to_numpy()
    dfund = np.max(np.abs(f_api[nov] - f_files[nov]))
    print(f"funding check (API vs files, rows to 2026-11-25): max |diff| {dfund:.2e}", flush=True)
    ts = seal["time"].to_numpy()
    rk = centred(seal["fwd"].to_numpy(), ts)
    m, sz = seal["margin"].to_numpy(), np.exp(seal["difficulty"].to_numpy())
    r1 = seal["ret_1d"].to_numpy(float)
    r1c = r1 - pd.Series(r1).groupby(ts).transform("mean").to_numpy()
    e5, mom, one = sides(m, ts, "split"), sides(r1c, ts, "split"), np.ones(len(seal))
    print(f"== SEALED: {seal['time'].min()} .. {seal['time'].max()}, {seal['time'].nunique()} bars, "
          f"E5 trades {int((e5 != 0).sum())} (long {int((e5 > 0).sum())})", flush=True)
    books = {"E5": (e5, sz), "MOM1": (mom, one), "REV1": (-mom, one)}
    if szr:
        sys.exit("SZR on the sealed rows needs the range heads: not wired (Round TRIO A did not pass)")
    res = {}
    for b, (sd, size) in books.items():
        for label, cost in (("maker", 0.0004), ("taker", 0.0010)):
            for fl, ret in (("", rk), ("+F", rk - f_api)):
                c, _, _ = day_capital(seal, sd, size, ret, cost)
                res[f"{b}{fl}-{label[0]}"] = r = stats([c.sort_index()])
                show(f"{b}{fl}-{label[0]}".ljust(8), r)
                if b == "E5" and label == "maker" and fl == "+F":
                    mon = c.groupby(c.index.to_period("M")).sum() * 100
                    print("   per month (%): " + " ".join(f"{k}:{v:+.2f}" for k, v in mon.items()), flush=True)
    seal.assign(f5=f_api, side=e5).to_parquet(Path(fund_dir).parent / "sealed_rows.parquet")
    v = res["E5+F-m"]
    verdict = "PASS" if v["mean"] > 0 and v["sr"] >= 0.05 else "WEAK" if v["mean"] > 0 else "FAIL"
    print(f"== verdict (pre-registered, E5 maker + funding): {verdict}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:7])
