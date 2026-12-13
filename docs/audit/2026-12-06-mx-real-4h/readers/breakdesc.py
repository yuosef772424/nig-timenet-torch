"""Round BREAKDESC (PREREGISTERED.md): what changed in the market in August 2026 (a description).
Per day d, causal: the 30 days d-30 .. d-1 of the 23 coins' ret_1d sampled at the 00:00 bars (one non-overlapping 24 h
return per coin per day), at least MIN_DAYS of the 30 days present. DISP, CORR, BTCVOL, BTCRET, MKT, FUND.
Periods: GOOD (folds 0-6 without DIP), DIP 2025-03-01 .. 2025-05-31, BREAK 2026-08-01 .. 2026-12-11.
Usage: breakdesc.py WD_OUT FOLD7_OUT SEALED_ROWS FUND_DIR   (FUND_DIR = the ext folder; the API files go to ../api)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from factattr import assemble, source_sealed, source_wd
from runs import runs_and_folds

WIN, MIN_DAYS = 30, 20
VARS = ["DISP", "CORR", "BTCVOL", "BTCRET", "MKT", "FUND"]
DIP = (pd.Timestamp("2025-03-01"), pd.Timestamp("2025-05-31"))
BREAK = (pd.Timestamp("2026-08-01"), pd.Timestamp("2026-12-11"))


def window(index, d, n=WIN):
    """The days d-n .. d-1 of ``index`` (strictly before d)."""
    return index[(index >= d - pd.Timedelta(days=n)) & (index < d)]


def day_vars(daily, btc, d):
    """DISP, CORR, BTCVOL, BTCRET, MKT of day d from ``daily`` (day x coin returns); NaN with < MIN_DAYS days."""
    w = daily.loc[window(daily.index, d)]
    if len(w) < MIN_DAYS:
        return dict.fromkeys(["DISP", "CORR", "BTCVOL", "BTCRET", "MKT"], np.nan)
    c = w.corr().to_numpy()
    n = c.shape[0]
    return {"DISP": float(w.std(axis=1, ddof=1).mean()), "CORR": float((np.nansum(c) - n) / (n * (n - 1))),
            "BTCVOL": float(w[btc].std(ddof=1)), "BTCRET": float(w[btc].sum()), "MKT": float(w.mean(axis=1).sum())}


def fund_day(fund, d):
    """Mean funding rate over the coins and the settlements of days d-30 .. d-1 (fund: time-indexed rate series)."""
    s = fund[(fund.index >= d - pd.Timedelta(days=WIN)) & (fund.index < d)]
    return float(s.mean()) if len(s) >= MIN_DAYS * 3 else np.nan


def load_funding(ext, api, coins):
    """All settlements of all coins as one series (time-indexed), the API files winning a shared settlement."""
    parts, ranges = [], {}
    for name, d in (("ext", ext), ("api", api)):
        got = []
        for c in coins:
            p = Path(d) / f"funding_{c}.parquet"
            if p.exists():
                f = pd.read_parquet(p)
                got.append(pd.DataFrame({"coin": c, "t": pd.to_datetime(f["calc_time"], unit="ms").dt.round("min"),
                                         "r": f["last_funding_rate"].astype(float), "src": name}))
        if got:
            g = pd.concat(got)
            ranges[name] = (g["t"].min(), g["t"].max(), g["coin"].nunique())
            parts.append(g)
    a = pd.concat(parts).drop_duplicates(["coin", "t"], keep="last")
    return a.groupby("t")["r"].mean(), ranges


def daily_returns(outs, sealed):
    """day x coin ret_1d at the 00:00 bars from the panel frames (WD folds 0-6, fold 7) and the sealed rows."""
    frames = []
    for out in outs:
        runs, folds = runs_and_folds(out)
        for f in folds:
            frames.append(pd.read_parquet(f"{runs[0][0]}/{f}_seed_{runs[0][1]}/panel_frame_test.parquet",
                                          columns=["time", "coin", "ret_1d"]))
    s = pd.read_parquet(sealed, columns=["time", "coin", "ret_1d"])
    frames.append(s)
    r = pd.concat(frames)
    r["time"] = pd.to_datetime(r["time"]).dt.tz_localize(None)
    r = r[r["time"].dt.hour == 0].drop_duplicates(["time", "coin"], keep="last")
    return r.pivot(index="time", columns="coin", values="ret_1d").sort_index()


def separates(good, brk, dip):
    p5, med, p95 = np.nanpercentile(good, [5, 50, 95])
    outside = brk < p5 or brk > p95
    same = (brk > med) == (dip > med)
    return bool(outside and same), (p5, med, p95)


def main(wd_out, f7_out, sealed, fund_dir):
    fund_dir = Path(fund_dir)
    api = fund_dir.parent / "api"
    daily = daily_returns([wd_out, f7_out], sealed)
    coins = list(daily.columns)
    btc = [c for c in coins if c.upper().startswith("BTC")]
    print(f"== daily returns: {len(daily)} days {daily.index.min().date()} .. {daily.index.max().date()}, "
          f"{len(coins)} coins; BTC column used: {btc}")
    d = assemble([(f, b) for f, b in source_wd(wd_out)] + [(f, b) for f, b in source_wd(f7_out)] +
                 [("sealed", source_sealed(sealed))])
    days = pd.DatetimeIndex(d["day"])
    miss = days.difference(daily.index)
    print(f"== E5 days {len(days)}; days without a 00:00 return row: {len(miss)} "
          f"{[x.date().isoformat() for x in miss[:10]]}{' ...' if len(miss) > 10 else ''}")
    if not api.exists() or not list(api.glob("funding_*.parquet")):
        from seal import api_funding
        api_funding(coins, pd.Timestamp("2026-11-28"), api)
    fund, ranges = load_funding(fund_dir, api, coins)
    for k, (a, b, n) in ranges.items():
        print(f"== funding source {k}: {a} .. {b}, {n} coins")
    rows = []
    for day in days:
        v = day_vars(daily, btc[0], day)
        v["FUND"] = fund_day(fund, day)
        rows.append(v)
    v = pd.DataFrame(rows, index=days)
    d = d.set_index("day")
    v["E5"] = d["E5"]
    v["fold"] = d["label"]
    print("== variable days defined: " + ", ".join(f"{k} {int(v[k].notna().sum())}/{len(v)}" for k in VARS))
    folds = v["fold"].str.startswith("fold_00") & (v["fold"] != "fold_007")
    dip = folds & (v.index >= DIP[0]) & (v.index <= DIP[1])
    good = folds & ~dip
    brk = (v.index >= BREAK[0]) & (v.index <= BREAK[1])
    print(f"== periods (days with E5): GOOD {int(good.sum())}, DIP {int(dip.sum())}, BREAK {int(brk.sum())}")
    print("== variable | GOOD 5% / 50% / 95% | GOOD mean | DIP mean | BREAK mean | separates")
    for k in VARS:
        g, di, b = v.loc[good, k].dropna(), v.loc[dip, k].dropna(), v.loc[brk, k].dropna()
        sep, (p5, med, p95) = separates(g.to_numpy(), b.mean(), di.mean())
        print(f"  {k:<7s} {p5:+.5f} / {med:+.5f} / {p95:+.5f} | {g.mean():+.5f} | {di.mean():+.5f} (n {len(di)}) | "
              f"{b.mean():+.5f} (n {len(b)}) | {'yes' if sep else 'no'}", flush=True)
    print("== printed only: E5 maker day mean (%) by tercile of each variable, terciles fitted on folds 0-6")
    for k in VARS:
        x = v.loc[folds, k].dropna()
        c1, c2 = np.percentile(x, [100 / 3, 200 / 3])
        cell = []
        for name, sel in (("folds 0-6", folds), ("BREAK", pd.Series(brk, index=v.index))):
            t = v.loc[sel, [k, "E5"]].dropna()
            parts = [t.loc[t[k] <= c1, "E5"], t.loc[(t[k] > c1) & (t[k] <= c2), "E5"], t.loc[t[k] > c2, "E5"]]
            cell.append(f"{name}: " + " / ".join(f"{p.mean() * 100:+.3f} (n {len(p)})" for p in parts))
        print(f"  {k:<7s} cuts {c1:+.5f} {c2:+.5f} | low / mid / high | " + " | ".join(cell), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
