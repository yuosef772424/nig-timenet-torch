"""Round 17 (PREREGISTERED.md, "Round 17"): five merges from the forest, read free on Y365's four seeds.
A panel as a second opinion | B breadth timing | C longer hold | D uncertainty filter | E short exits by range.
Usage: forest_merges.py Y365_OUT Y365B_OUT PANEL_OUT
  (seeds 0 / 1 from the first, 2 / 3 from the second; PANEL_OUT = panel-rolling-001/out, its seeds 0 / 1)"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin, rank_ic
from books_side import day_pnl, sides
from edge import fwd
from read_r5 import load

TAKER = 0.0016


def centred(v, ts):
    return v - pd.Series(v).groupby(ts).transform("mean").to_numpy()


def panel_scores(panel_out, seed):
    frames = [pd.read_parquet(f"{d}/panel_frame_test.parquet", columns=["time", "coin", "mu"])
              for d in sorted(glob.glob(f"{panel_out}/fold_*_seed_{seed}"))]
    p = pd.concat(frames).drop_duplicates(["time", "coin"], keep="last")
    p["time"] = pd.to_datetime(p["time"]).dt.tz_localize(None)
    return p.rename(columns={"mu": "pmu"})


def breadth_book(j, m, r5):
    """B: per timestamp, breadth = mean margin, basket = mean 5-bar move; long the basket (1 / 5 of the capital per
    timestamp, as a 5-bar hold) when breadth is above its trailing 30-day median, against always long."""
    d = pd.DataFrame({"t": j["time"].to_numpy(), "m": m, "r": r5}).groupby("t").agg(b=("m", "mean"), r=("r", "mean"))
    d = d.dropna().sort_index()
    med = d["b"].rolling("30D").median().shift(1)
    on = (d["b"] > med).astype(float).where(med.notna())
    keep = on.notna()
    d, on = d[keep], on[keep]
    corr = d["b"].rank().corr(d["r"].rank())
    day = d.index.floor("D")
    timing = (on * (d["r"] - RT) / 5).groupby(day).sum()
    always = ((d["r"] - RT) / 5).groupby(day).sum()
    return corr, timing - always, float(on.mean())


def range_exit(j, x):
    """E: the coin move of a short held 5 bars, closed at entry x exp(-x R) when the path's low reaches it first."""
    out = np.full(len(j), np.nan)
    for _, g in j.groupby("coin"):
        g = g.sort_values("time")
        t = g["time"].to_numpy().astype("datetime64[h]").astype(np.int64)
        lr = np.log1p(g["y_ret"].to_numpy())
        lo = g["fut_low"].to_numpy()
        rng_ = pd.Series(g["fut_high"].to_numpy() - lo).rolling(14).mean().shift(1).to_numpy()
        cs = np.concatenate([[0], np.cumsum(lr)])
        n = len(g)
        v = np.full(n, np.nan)
        for i in range(n - 4):
            if t[i + 4] - t[i] != 16 or not np.isfinite(rng_[i]):
                continue
            level = -x * rng_[i]
            v[i] = np.expm1(cs[i + 5] - cs[i])
            for b in range(5):
                if cs[i + b] - cs[i] + lo[i + b] <= level:
                    v[i] = np.expm1(level)
                    break
        out[g.index.to_numpy()] = v
    return out


def main(a, b, panel_out):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    panels = {s: panel_scores(panel_out, s) for s in (0, 1)}
    day, gross, corr_b, info = {}, {}, {}, []

    def add(key, i, f, series, g=None):
        day.setdefault(key, {}).setdefault(i, {})[f] = series
        if g is not None:
            gross.setdefault(key, {}).setdefault(f, []).append(g)

    for f, fold in enumerate(folds):
        print(f"== {fold}", flush=True)
        for i, (o, seed) in enumerate(runs):
            j = load(f"{o}/{fold}_seed_{seed}")
            ts, m, s = j["time"].to_numpy(), margin(j), np.exp(j["y_close_difficulty"].to_numpy())
            r5 = fwd(j, 5)
            rel5 = centred(r5, ts)
            side = sides(m, ts, "split")
            tr = (side != 0) & np.isfinite(rel5)
            add("split", i, f, day_pnl(j, side, s, rel5), side[tr] * rel5[tr])
            # A
            p = j[["time", "coin"]].merge(panels[seed % 2], on=["time", "coin"], how="left")
            pmu = p["pmu"].to_numpy()
            has = np.isfinite(pmu)
            pr = pd.Series(np.where(has, pmu, np.nan)).groupby(ts).rank(pct=True).to_numpy()
            agree = tr & has & (((side > 0) & (pr > 0.5)) | ((side < 0) & (pr <= 0.5)))
            dis = tr & has & ~agree
            for key, keep in (("A_agree", agree), ("A_disagree", dis)):
                add(key, i, f, day_pnl(j, np.where(keep, side, 0.0), s, rel5), side[keep] * rel5[keep])
            sub = has
            js = j[sub].reset_index(drop=True)
            c_pm = rank_ic(js, pmu[sub], m[sub])
            ic_p = rank_ic(js, pmu[sub], rel5[sub])
            ic_m = rank_ic(js, m[sub], rel5[sub])
            info.append(f"  {fold} seed {seed}: A joined {has.mean():.2f} corr(panel, margin) {c_pm:+.3f} "
                        f"IC panel {ic_p:+.4f} IC margin {ic_m:+.4f} | trades agree {agree.sum()} dis {dis.sum()}")
            # B
            cb, diff, share_on = breadth_book(j, m, r5)
            corr_b.setdefault(f, []).append(cb)
            add("B_timing_minus_long", i, f, diff)
            info[-1] += f" | B corr {cb:+.3f} on {share_on:.2f}"
            # C
            for k in (10, 20):
                rk = centred(fwd(j, k), ts)
                ok = (side != 0) & np.isfinite(rk)
                for cost in (RT, TAKER):
                    add(f"C{k}_{cost}", i, f, day_pnl(j, side, s, rk, cost) * 5 / k,
                        side[ok] * rk[ok] if cost == RT else None)
            add(f"C5_{TAKER}", i, f, day_pnl(j, side, s, rel5, TAKER))
            # D
            diff_med = pd.Series(j["y_close_difficulty"].to_numpy()).groupby(ts).transform("median").to_numpy()
            keep_d = j["y_close_difficulty"].to_numpy() < diff_med
            sd_ = np.where(keep_d, side, 0.0)
            trd = (sd_ != 0) & np.isfinite(rel5)
            add("D_calm", i, f, day_pnl(j, sd_, s, rel5), sd_[trd] * rel5[trd])
            # E
            short = sides(m, ts, "short5")
            mean5 = pd.Series(r5).groupby(ts).transform("mean").to_numpy()
            trs = (short != 0) & np.isfinite(rel5)
            add("E_short5", i, f, day_pnl(j, short, s, rel5), short[trs] * rel5[trs])
            for x in (0.5, 1.0):
                re = range_exit(j, x) - mean5
                tre = (short != 0) & np.isfinite(re)
                add(f"E_short5_exit{x}", i, f, day_pnl(j, short, s, re), short[tre] * re[tre])
            print(info[-1], flush=True)

    n = len(runs)
    print(f"== pooled avg{n} (round 6 rule: >= 5/7 folds > 0, CI > 0)")
    for key in day:
        per_fold = [pd.concat([day[key][i][f] for i in range(n)], axis=1).fillna(0.0).mean(1)
                    for f in range(len(folds))]
        v = pd.concat(per_fold)
        lo, hi = boot_ci(v.to_numpy())
        g = ""
        if key in gross:
            allg = np.concatenate([x for f in gross[key] for x in gross[key][f]])
            g = f" | gross/trade {allg.mean() * 100:+.3f}% n {len(allg)}"
        print(f"  {key:22s} {v.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
              f"{sum(x.mean() > 0 for x in per_fold)}/{len(folds)} | per fold "
              + " ".join(f"{x.mean() * 100:+.2f}" for x in per_fold) + g)
    ga = [np.concatenate(gross["A_agree"][f]).mean() - np.concatenate(gross["A_disagree"][f]).mean()
          for f in range(len(folds))]
    print("  A agree - disagree gross per fold: " + " ".join(f"{x * 100:+.3f}" for x in ga)
          + f" | > 0 on {sum(x > 0 for x in ga)}/{len(folds)}")
    cbm = [np.mean(corr_b[f]) for f in range(len(folds))]
    print("  B breadth-basket corr per fold (avg over seeds): " + " ".join(f"{x:+.3f}" for x in cbm)
          + f" | > 0 on {sum(x > 0 for x in cbm)}/{len(folds)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
