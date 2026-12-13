"""Round LIVE reader (PREREGISTERED.md "Round LIVE"): E5 on fold 7 (2026-06-18 .. 2026-09-26) per 8-seed draw and for
both draws together, at maker (0.0004 a round trip) and taker (0.0010), per capital as e5_long.py. Printed per draw:
day mean, SR / day, block CI90, Calmar, maxDD; per month the summed per-capital day P&L; the long and short legs; hit
rate, win / loss and trades per day. Then the verdict of the pre-registration.
Usage: live_read.py OUT_A [OUT_B]   (each the out folder of one draw; fold 7 is the only fold read)"""
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import sides
from e5_long import day_capital, show, stats
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

KEY = ["time", "coin"]
MAKER, TAKER = 0.0004, 0.0010


def frame(runs, fold):
    tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
    j = tabs[0]
    idx = pd.MultiIndex.from_frame(j[KEY])
    m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
    s = np.exp(np.mean([t.set_index(KEY)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
    ts = j["time"].to_numpy()
    return j, sides(m, ts, "split"), s, centred(fwd(j, 5), ts)


def report(name, runs, fold):
    j, sd, s, rk = frame(runs, fold)
    out = {}
    print(f"== {name}: {len(runs)} seeds, {fold}, {j['time'].min()} .. {j['time'].max()}, E5 trades "
          f"{int((sd != 0).sum())} (long {int((sd > 0).sum())})", flush=True)
    for label, cost in (("maker", MAKER), ("taker", TAKER)):
        cap, pnl, _ = day_capital(j, sd, s, rk, cost)
        r = stats([cap.sort_index()])
        out[label] = r
        show(label, r)
        if label == "maker":
            month = cap.groupby(pd.to_datetime(cap.index).to_period("M")).sum()
            print("   per month (summed per-capital day P&L, %): " +
                  " ".join(f"{p}:{v * 100:+.2f}" for p, v in month.items()))
    for leg, mask in (("long", sd > 0), ("short", sd < 0)):
        cap, _, _ = day_capital(j, np.where(mask, sd, 0.0), s, rk, MAKER)
        print(f"   {leg} leg alone (maker): day {cap.mean() * 100:+.3f}% SR/day {cap.mean() / cap.std():.4f}")
    sel = (sd != 0) & np.isfinite(rk)
    net = sd[sel] * rk[sel] - MAKER
    win, loss = net[net > 0], net[net <= 0]
    days = j["time"].dt.floor("D").to_numpy()[sel]
    print(f"   hit {len(win) / len(net):.3f} win/loss {win.mean() / -loss.mean():.2f} trades/day "
          f"{len(net) / len(np.unique(days)):.2f}", flush=True)
    return out


def main(*outs):
    res = {}
    allruns = []
    for o in outs:
        runs, folds = runs_and_folds(o)
        fold = [f for f in folds if f.startswith("fold_007")]
        if not fold:
            raise SystemExit(f"{o}: no fold 7")
        res[o] = report(o.rstrip("/").split("/")[-2], runs, fold[0])
        allruns += runs
    if len(outs) > 1:
        report("both draws (16 seeds), printed only", allruns, "fold_007")
    ok = [r["maker"]["mean"] > 0 for r in res.values()]
    full = [r["maker"]["mean"] > 0 and r["taker"]["mean"] > 0 and r["maker"]["sr"] >= 0.05 for r in res.values()]
    verdict = ("PASS" if all(full) else "PROMISING" if all(ok) else "FAIL" if not any(ok) else "INCONCLUSIVE")
    print(f"== verdict (pre-registered, {len(res)} draw(s)): {verdict}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
