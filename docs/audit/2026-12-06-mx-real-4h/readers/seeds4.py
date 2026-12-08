"""Round 9 follow-up (PREREGISTERED.md, "Round 9 follow-up"): W2 judged on its four seeds (0 / 1 from round 6, 2 / 3
from W2b), and the seed-ensemble book.
- "avg4": the four seed books held side by side with a quarter of the capital each (the day P&L is the mean of the
  four seeds' day P&L); this is the pre-registered "judged again on all four seeds pooled".
- "ens4": one book from the mean margin of the four seed models on the same (coin, time) rows (and the mean s for the
  1 / s size); the same rule as round 6's book (top 5 % per timestamp by |margin|, 5-bar hold, maker 0.0004 x w).
Both are read with round 6's accept rule (>= 5 / 7 folds above 0, pooled day CI above 0, above the top-risk and random
placebos). Also printed (not judged): ens4's absolute, no5, unit and streak >= 1 books.
Usage: seeds4.py W2_OUT W2B_OUT"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd  # noqa: E402
from read_r5 import load  # noqa: E402

RT, Q = 0.0004, 0.05


def boot_ci(day_vals, n=2000, seed=0):
    r = np.random.default_rng(seed)
    v = np.asarray(day_vals)
    means = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return np.quantile(means, [0.05, 0.95])


def margin(j):
    lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, 0] - p[:, 1]


def book(j, m, s, ret, kind="rel", unit=False, keep=None):
    """Day P&L series of the top-Q |m| book (sign of m is the side), sized clip(mean(s) / s, 0.2, 5) or 1."""
    ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    rk = pd.Series(np.abs(m)).groupby(ts).rank(pct=True).to_numpy()
    side = np.where(rk > 1 - Q, np.sign(m), 0.0)
    if kind == "risk":
        side = np.where(pd.Series(s).groupby(ts).rank(pct=True).to_numpy() > 1 - Q, 1.0, 0.0)
    if keep is not None:
        side = np.where(keep, side, 0.0)
    w = np.ones(len(j)) if unit else np.clip(s.mean() / s, 0.2, 5.0)
    sel = (side != 0) & np.isfinite(ret)
    pnl = w[sel] * (side[sel] * ret[sel] - RT)
    return pd.Series(pnl).groupby(j["time"].dt.floor("D").to_numpy()[sel]).sum(), side


def streak(j, side):
    """Causal, as streak_r6.streaks: consecutive previous 4 h bars at which the coin was in the book on the same side
    (0 for a new entry; rows not in the book get -1)."""
    order = np.lexsort((j["time"].to_numpy(), j["coin"].to_numpy()))
    coin, t, sd = j["coin"].to_numpy()[order], j["time"].to_numpy()[order], side[order]
    st = np.full(len(j), -1)
    run = 0
    for i in range(len(order)):
        if sd[i] == 0:
            run = 0
            continue
        cont = i and coin[i] == coin[i - 1] and t[i] - t[i - 1] == np.timedelta64(4, "h") and sd[i] == sd[i - 1]
        run = run + 1 if cont else 0
        st[order[i]] = run
    return st


def line(name, parts, folds_pos, n_folds):
    day = pd.concat(parts)
    lo, hi = boot_ci(day.to_numpy())
    print(f"  {name:12s}: day P&L mean {day.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] days {len(day)} "
          f"winning days {(day > 0).mean():.2f} | folds above 0: {folds_pos}/{n_folds}")


w2, w2b = sys.argv[1], sys.argv[2]
runs = [(w2, 0), (w2, 1), (w2b, 2), (w2b, 3)]
folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{w2}/fold_*_seed_0")})
acc = {k: [] for k in ("avg4", "avg4 risk", "ens4", "ens4 abs", "ens4 risk", "ens4 rand", "ens4 no5",
                       "ens4 unit", "ens4 new", "ens4 streak>=1")}
pos = {k: 0 for k in acc}
rng = np.random.default_rng(0)
for fold in folds:
    frames = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
    key = ["coin", "time"]
    base = frames[0]
    ms, ss = [], []
    for f in frames:
        g = base[key].merge(f[key + [c for c in f.columns if "decision_logits" in c] + ["y_close_difficulty"]],
                            on=key, how="left", validate="1:1")
        ms.append(margin(g))
        ss.append(np.exp(g["y_close_difficulty"].to_numpy()))
    ok = np.all([np.isfinite(m) for m in ms], axis=0)
    j = base[ok].reset_index(drop=True)
    ms = [m[ok] for m in ms]
    ss = [s[ok] for s in ss]
    ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    r5 = fwd(j, 5)
    rel5 = r5 - pd.Series(r5).groupby(ts).transform("mean").to_numpy()
    # avg4: the four seed books side by side, a quarter of the capital each
    per = [book(j, m, s, rel5)[0] for m, s in zip(ms, ss, strict=True)]
    avg = pd.concat(per, axis=1).fillna(0.0).mean(1)
    acc["avg4"].append(avg)
    pos["avg4"] += avg.mean() > 0
    rk = pd.concat([book(j, m, s, rel5, "risk")[0] for m, s in zip(ms, ss, strict=True)], axis=1).fillna(0.0).mean(1)
    acc["avg4 risk"].append(rk)
    pos["avg4 risk"] += rk.mean() > 0
    # ens4: one book from the mean margin and the mean s
    m4, s4 = np.mean(ms, axis=0), np.mean(ss, axis=0)
    day, side = book(j, m4, s4, rel5)
    acc["ens4"].append(day)
    pos["ens4"] += day.mean() > 0
    long_share = np.mean(side[side != 0] > 0)
    u = pd.Series(rng.random(len(j))).groupby(ts).rank(pct=True).to_numpy()
    rside = np.where(u > 1 - Q, np.where(rng.random(len(j)) < long_share, 1.0, -1.0), 0.0)
    w4 = np.clip(s4.mean() / s4, 0.2, 5.0)
    for name, sd in (("ens4 rand", rside),):
        sel = (sd != 0) & np.isfinite(rel5)
        d = pd.Series(w4[sel] * (sd[sel] * rel5[sel] - RT)).groupby(j["time"].dt.floor("D").to_numpy()[sel]).sum()
        acc[name].append(d)
        pos[name] += d.mean() > 0
    top5 = set(j.loc[side != 0, "coin"].value_counts().head(5).index)
    st = streak(j, side)
    for name, kw in (("ens4 abs", dict(ret=r5)), ("ens4 risk", dict(ret=rel5, kind="risk")),
                     ("ens4 no5", dict(ret=rel5, keep=~j["coin"].isin(top5).to_numpy())),
                     ("ens4 unit", dict(ret=rel5, unit=True)), ("ens4 new", dict(ret=rel5, keep=st == 0)),
                     ("ens4 streak>=1", dict(ret=rel5, keep=st >= 1))):
        d = book(j, m4, s4, **kw)[0]
        acc[name].append(d)
        pos[name] += d.mean() > 0
    corr = np.corrcoef(ms)[np.triu_indices(4, 1)]
    print(f"  {fold}: rows {len(j)} (of {len(frames[0])}) | seed margins corr {corr.min():+.2f}..{corr.max():+.2f} "
          f"| ens4 long share {long_share:.2f} | ens4 {day.mean() * 100:+.3f}% a day | avg4 {avg.mean() * 100:+.3f}% "
          f"| seeds " + " ".join(f"{p.mean() * 100:+.3f}" for p in per))
print("== W2 four seeds (0 / 1 from modular-rolling-w2-001, 2 / 3 from modular-rolling-w2b-001)")
for k in acc:
    line(k, acc[k], pos[k], len(folds))
