"""Round BAND (PREREGISTERED.md "Round BAND"): fade the predicted high / low of the range heads with maker limit orders,
on 1 h candles. Book only. A row = (coin, decision close t); P0 = the close of the candle opening at t - 1 h.
  sell limit at hi = P0 (1 + |pred_high|), buy limit at lo = P0 (1 - |pred_low|); a side fills at the first 1 h candle
  (opening t, t + 1 h, ...) with high >= hi x 1.0005 / low <= lo x 0.9995; both in one candle: skipped; after a fill
  the other side is cancelled and a take-profit at P0 fills at the first LATER candle crossing P0 by the same 0.05 %;
  otherwise closed at the close of t + H at market. Costs: entry maker 0.0002, take-profit maker 0.0002, time exit
  taker 0.0005. Returns are per unit of the ENTRY price. Day P&L (per capital, w = 1) = the mean net return of the
  trades filled from the rows of that decision day. BANDB: hi / lo from the fut_high / fut_low of the row H earlier.
Usage: band.py NAME FOLDS CANDLE_DIR OUT [OUT ...]   (FOLDS: "all" or a comma list; CANDLE_DIR/<COIN>.parquet with a
timestamp column = candle OPEN time, UTC)."""
import json
import os
import sys

import numpy as np
import pandas as pd
from e5_long import show, stats
from runs import runs_and_folds

MARGIN, C_MAKER, C_TAKER = 0.0005, 0.0002, 0.0005
KEY = ["time", "coin"]


def load_candles(candle_dir, coin):
    d = pd.read_parquet(f"{candle_dir}/{coin}.parquet")
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_localize(None)
    d = d.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    grid = pd.date_range(d.index[0], d.index[-1], freq="1h")
    return d[["high", "low", "close"]].reindex(grid)


def windows(cd, t, nh):
    """Per row of decision times ``t``: P0 (close of the candle opening at t - 1 h), the high / low / close of the nh
    candles opening at t, t + 1 h, ... (NaN where the candle file has no candle)."""
    g0 = cd.index[0]
    i0 = ((pd.DatetimeIndex(t) - g0) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64) - 1
    idx = i0[:, None] + 1 + np.arange(nh)[None, :]
    ok = (i0 >= 0) & (idx[:, -1] < len(cd))
    idx = np.where(ok[:, None], idx, 0)
    h, lo, c = (cd[k].to_numpy()[idx] for k in ("high", "low", "close"))
    p0 = np.where(ok, cd["close"].to_numpy()[np.where(ok, i0, 0)], np.nan)
    for a in (h, lo, c):
        a[~ok] = np.nan
    return p0, h, lo, c


def first(hit):
    """Index of the first True along axis 1 (n where none)."""
    n = hit.shape[1]
    return np.where(hit.any(1), hit.argmax(1), n)


def trades(p0, h, lo, c, ph, pl):
    """One row = one trade. Returns net (NaN: no fill / skipped / no data), side (+1 long, -1 short, 0), kind
    (1 take-profit, 2 time exit, 0 none), crossed (both sides in the same candle)."""
    n, nh = h.shape
    hi, lw = p0 * (1 + np.abs(ph)), p0 * (1 - np.abs(pl))
    fs = first(h >= (hi * (1 + MARGIN))[:, None])
    fb = first(lo <= (lw * (1 - MARGIN))[:, None])
    valid = np.isfinite(p0) & np.isfinite(hi) & np.isfinite(lw) & np.isfinite(c[:, -1])
    crossed = valid & (fs == fb) & (fs < nh)
    short, long_ = valid & (fs < fb), valid & (fb < fs)
    jf = np.where(short, fs, np.where(long_, fb, nh))
    after = np.arange(nh)[None, :] > jf[:, None]
    tp_s = first(after & (lo <= (p0 * (1 - MARGIN))[:, None]))
    tp_l = first(after & (h >= (p0 * (1 + MARGIN))[:, None]))
    tp = np.where(short, tp_s, tp_l) < nh
    entry = np.where(short, hi, lw)
    exit_px = np.where(tp, p0, c[:, -1])
    gross = np.where(short, entry - exit_px, exit_px - entry) / entry
    net = gross - C_MAKER - np.where(tp, C_MAKER, C_TAKER)
    fill = short | long_
    side = np.where(short, -1, np.where(long_, 1, 0))
    return (np.where(fill, net, np.nan), side, np.where(fill, np.where(tp, 1, 2), 0), crossed)


def establish(candles, j, hb_list=(1, 5)):
    """P0 check and H: print the match rates on fold rows (``j`` has time, coin, y_ret, fut_high, fut_low)."""
    res = {hb: [0, 0, 0, 0, 0] for hb in hb_list}
    y_match = y_n = 0
    for coin, g in j.groupby("coin"):
        cd = candles[coin]
        t = g["time"].to_numpy()
        p0, _, _, c4 = windows(cd, t, 4)
        r = c4[:, -1] / p0 - 1
        okr = np.isfinite(r) & np.isfinite(g["y_ret"].to_numpy())
        y_match += int((np.abs(r - g["y_ret"].to_numpy())[okr] < 1e-6).sum())
        y_n += int(okr.sum())
        for hb in hb_list:
            p0, h, lo, _ = windows(cd, t, 4 * hb)
            rh, rl = h.max(1) / p0 - 1, lo.min(1) / p0 - 1
            for k, (a, b) in enumerate(((rh, g["fut_high"].to_numpy()), (rl, g["fut_low"].to_numpy()))):
                ok = np.isfinite(a) & np.isfinite(b)
                res[hb][2 * k] += int((np.abs(a - b)[ok] < 1e-6).sum())
                res[hb][2 * k + 1] += int((np.abs(a - b)[ok] < 1e-3).sum())
            res[hb][4] += int((np.isfinite(rh) & np.isfinite(g["fut_high"].to_numpy())).sum())
    return y_match, y_n, res


def day_series(time, net):
    ok = np.isfinite(net)
    return pd.Series(net[ok]).groupby(pd.DatetimeIndex(time[ok]).floor("D")).mean().sort_index()


def fmt(a, b):
    return f"{a / b * 100:.2f}%" if b else "n/a"


def summary(label, rows):
    """Print the trade statistics of one line. ``rows``: DataFrame time, net, side, kind, crossed, valid."""
    f = rows[rows["kind"] > 0]
    n = int(rows["valid"].sum())
    print(f"  [{label}] rows {n}, filled {len(f)} ({fmt(len(f), n)}), both-crossed {int(rows['crossed'].sum())} "
          f"({fmt(rows['crossed'].sum(), n)}), take-profit {fmt((f['kind'] == 1).sum(), len(f))} of fills, "
          f"time-exit {fmt((f['kind'] == 2).sum(), len(f))} of fills", flush=True)
    for nm, sd in (("all", None), ("long", 1), ("short", -1)):
        g = f if sd is None else f[f["side"] == sd]
        if not len(g):
            print(f"      {nm:5s} no fills")
            continue
        w, ls = g["net"][g["net"] > 0], g["net"][g["net"] <= 0]
        wl = w.mean() / -ls.mean() if len(w) and len(ls) else float("nan")
        print(f"      {nm:5s} fills {len(g):6d} net mean {g['net'].mean() * 100:+.4f}% hit {np.mean(g['net'] > 0):.3f} "
              f"w/l {wl:.3f} tp {fmt((g['kind'] == 1).sum(), len(g))}", flush=True)


def main(name, folds_arg, candle_dir, *outs):
    runs, folds = runs_and_folds(*outs)
    if folds_arg != "all":
        folds = [f for f in folds if f in folds_arg.split(",")]
    coins = None
    candles = {}
    lines = {"BAND": 1.0, "BAND k=0.5": 0.5, "BANDB": None}
    acc = {ln: [] for ln in lines}                 # per line: list of per-fold day series
    allrows = {ln: [] for ln in lines}
    hb = None
    print(f"== {name}: {len(runs)} seeds, folds {folds}", flush=True)
    for fold in folds:
        tabs = [pd.read_parquet(f"{o}/{fold}_seed_{x}/panel_frame_test.parquet") for o, x in runs]
        for t in tabs:
            t["time"] = pd.to_datetime(t["time"])
        j = tabs[0][KEY + ["y_ret", "fut_high", "fut_low"]].reset_index(drop=True)
        idx = pd.MultiIndex.from_frame(j[KEY])
        for col in ("pred_high", "pred_low"):
            j[col] = np.mean([t.set_index(KEY)[col].reindex(idx).to_numpy(float) for t in tabs], axis=0)
        if coins is None:
            coins = sorted(j["coin"].unique())
            candles = {c: load_candles(candle_dir, c) for c in coins}
            print(f"== coins {len(coins)}, candles {min(d.index[0] for d in candles.values())} .. "
                  f"{max(d.index[-1] for d in candles.values())}; candle gaps (NaN rows): "
                  f"{ {c: int(d['close'].isna().sum()) for c, d in candles.items() if d['close'].isna().any()} }")
        if hb is None:
            ym, yn, res = establish(candles, j)
            print(f"== P0 check ({fold}): close(t + 4 h) / close(t) - 1 == y_ret within 1e-6: {ym}/{yn} = "
                  f"{ym / yn:.4f}", flush=True)
            if ym / yn < 0.99:
                sys.exit("P0 check below 99 %: stop")
            for h_, v in res.items():
                n = v[4]
                print(f"== H check: {h_} bar(s): fut_high match 1e-6 {v[0] / n:.4f} (1e-3 {v[1] / n:.4f}), fut_low "
                      f"match 1e-6 {v[2] / n:.4f} (1e-3 {v[3] / n:.4f}), n {n}", flush=True)
            hb = max(res, key=lambda k_: res[k_][0] + res[k_][2])
            print(f"== H = {hb} bar(s) = {4 * hb} candles (the better match)", flush=True)
            print(f"== signs: pred_high < 0 share {np.mean(j['pred_high'] < 0):.4f}, pred_low > 0 share "
                  f"{np.mean(j['pred_low'] > 0):.4f}, fut_high < 0 share {np.mean(j['fut_high'] < 0):.4f}, fut_low > 0 "
                  f"share {np.mean(j['fut_low'] > 0):.4f} (first fold)", flush=True)
        nh = 4 * hb
        # the row H earlier of the same coin (causal baseline): fut_high / fut_low at time - H
        prev = j[KEY + ["fut_high", "fut_low"]].copy()
        prev["time"] = prev["time"] + pd.Timedelta(hours=nh)
        prev = prev.rename(columns={"fut_high": "bh", "fut_low": "bl"})
        j = j.merge(prev, on=KEY, how="left")
        parts = {ln: [] for ln in lines}
        for coin, g in j.groupby("coin", sort=False):
            p0, h, lo, c = windows(candles[coin], g["time"].to_numpy(), nh)
            for ln, k in lines.items():
                if k is None:
                    ph, pl = g["bh"].to_numpy(float), g["bl"].to_numpy(float)
                else:
                    ph, pl = k * g["pred_high"].to_numpy(float), k * g["pred_low"].to_numpy(float)
                net, side, kind, crossed = trades(p0, h, lo, c, ph, pl)
                valid = np.isfinite(p0) & np.isfinite(ph) & np.isfinite(pl) & np.isfinite(c[:, -1])
                parts[ln].append(pd.DataFrame({"time": g["time"].to_numpy(), "net": net, "side": side, "kind": kind,
                                               "crossed": crossed, "valid": valid}))
        for ln in lines:
            d = pd.concat(parts[ln], ignore_index=True)
            allrows[ln].append(d)
            acc[ln].append(day_series(d["time"].to_numpy(), d["net"].to_numpy()))
        print(f"== {fold}: rows {len(j)}, BAND fills {int((allrows['BAND'][-1]['kind'] > 0).sum())}", flush=True)
    out = {}
    for ln in lines:
        d = pd.concat(allrows[ln], ignore_index=True)
        print(f"== {name} {ln}:")
        summary(ln, d)
        r = stats(acc[ln])
        show(ln[:10], r)
        pooled = pd.concat(acc[ln])
        yr = pooled.groupby(pooled.index.year).agg(["mean", "count"])
        print("  per year day mean: " + ", ".join(f"{y} {m * 100:+.3f}% ({int(c)} d)" for y, (m, c) in yr.iterrows()),
              flush=True)
        f = d[d["kind"] > 0]
        out[ln] = {"net": float(f["net"].mean()), "day": r["mean"], "sr": r["sr"]}
    b, bb = out["BAND"], out["BANDB"]
    judged = name.lower().startswith("fold7") is False
    if not judged:
        print(f"== {name}: printed only (not judged)")
        return
    pass_c = b["net"] > 0 and b["day"] > 0 and b["sr"] >= 0.05 and b["sr"] >= bb["sr"]
    verdict = "PASS" if pass_c else ("PROMISING" if b["net"] > 0 else "FAIL")
    print(f"== {name} BAND: net mean/trade {b['net'] * 100:+.4f}% (>0 {b['net'] > 0}), day mean {b['day'] * 100:+.4f}% "
          f"(>0 {b['day'] > 0}), SR/day {b['sr']:.4f} (>= 0.05 {b['sr'] >= 0.05}), BANDB SR/day {bb['sr']:.4f} "
          f"(BAND >= BANDB {b['sr'] >= bb['sr']}) -> this draw alone: {verdict}", flush=True)
    os.makedirs("/content/band", exist_ok=True)
    json.dump({"verdict": verdict}, open(f"/content/band/verdict_{name}.json", "w"))
    other = [n_ for n_ in ("WD", "e8") if n_ != name and os.path.exists(f"/content/band/verdict_{n_}.json")]
    if other:
        vs = [verdict, json.load(open(f"/content/band/verdict_{other[0]}.json"))["verdict"]]
        both = "PASS" if vs == ["PASS", "PASS"] else ("FAIL" if "FAIL" in vs else "PROMISING")
        print(f"== VERDICT (both draws, {name} {vs[0]}, {other[0]} {vs[1]}): {both}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
