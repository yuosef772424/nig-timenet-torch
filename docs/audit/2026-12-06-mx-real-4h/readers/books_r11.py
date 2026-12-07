"""Round 11 (PREREGISTERED.md, "Round 11"): book choices on W2's four seeds, no training.
- base: round 6's book (top 5 % per timestamp by |decision margin|, side = its sign);
- mu5 / mu10: ranked and signed by the close mean centred within the timestamp;
- m10 / m20: the margin book with a wider cut.
Every position is sized clip(mean(s) / s, 0.2, 5) x 0.05 / Q (the same capital as the 5 % book), held 5 bars on the
relative move, maker 0.0004 x size. Judged on avg4 (the four seed books side by side, a quarter of the capital each).
Usage: books_r11.py W2_OUT W2B_OUT   (seeds 0 / 1 from the first, 2 / 3 from the second)"""
import glob
import sys

import numpy as np
import pandas as pd
from edge import fwd
from read_r5 import load

RT = 0.0004
BOOKS = {"base": ("m", 0.05), "mu5": ("mu", 0.05), "m10": ("m", 0.10), "m20": ("m", 0.20), "mu10": ("mu", 0.10)}


def boot_ci(v, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.quantile(v[r.integers(0, len(v), (n, len(v)))].mean(1), [0.05, 0.95])


def margin(j):
    lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, 0] - p[:, 1]


def rel_move(j):
    r5 = fwd(j, 5)
    return r5 - pd.Series(r5).groupby(j["time"].to_numpy()).transform("mean").to_numpy()


def score(j, kind):
    if kind == "m":
        return margin(j)
    mu = j["mu"].to_numpy()
    return mu - pd.Series(mu).groupby(j["time"].to_numpy()).transform("mean").to_numpy()


def book(j, sc, q, s, ret, mode="book", rng=None, long_share=0.5, keep=None):
    """Day P&L of the top-q |sc| book; mode 'risk' takes the top-q s (long), 'rand' a random top-q with long_share."""
    ts = j["time"].to_numpy()
    if mode == "risk":
        side = np.where(pd.Series(s).groupby(ts).rank(pct=True).to_numpy() > 1 - q, 1.0, 0.0)
    elif mode == "rand":
        u = pd.Series(rng.random(len(j))).groupby(ts).rank(pct=True).to_numpy()
        side = np.where(u > 1 - q, np.where(rng.random(len(j)) < long_share, 1.0, -1.0), 0.0)
    else:
        side = np.where(pd.Series(np.abs(sc)).groupby(ts).rank(pct=True).to_numpy() > 1 - q, np.sign(sc), 0.0)
    if keep is not None:
        side = np.where(keep, side, 0.0)
    w = np.clip(s.mean() / s, 0.2, 5.0) * (0.05 / q)
    sel = (side != 0) & np.isfinite(ret)
    pnl = w[sel] * (side[sel] * ret[sel] - RT)
    return pd.Series(pnl).groupby(j["time"].dt.floor("D").to_numpy()[sel]).sum(), side


def rank_ic(j, sc, ret):
    d = pd.DataFrame({"t": j["time"].to_numpy(), "p": sc, "r": ret}).dropna()
    d["p"] = d.groupby("t")["p"].rank()
    d["r"] = d.groupby("t")["r"].rank()
    return d.groupby("t")[["p", "r"]].corr().xs("p", level=1)["r"].mean()


def main(w2, w2b):
    runs = [(w2, 0), (w2, 1), (w2b, 2), (w2b, 3)]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{w2}/fold_*_seed_0")})
    kinds = ("book", "risk", "rand", "no5")
    day = {(b, k, i): [] for b in BOOKS for k in kinds for i in range(4)}
    rng = np.random.default_rng(0)
    for fold in folds:
        print(f"== {fold}")
        for i, (o, seed) in enumerate(runs):
            j = load(f"{o}/{fold}_seed_{seed}")
            s = np.exp(j["y_close_difficulty"].to_numpy())
            ret = rel_move(j)
            ics = []
            for b, (kind, q) in BOOKS.items():
                sc = score(j, kind)
                d, side = book(j, sc, q, s, ret)
                ls = float(np.mean(side[side != 0] > 0))
                top5 = set(j.loc[side != 0, "coin"].value_counts().head(5).index)
                day[(b, "book", i)].append(d)
                day[(b, "risk", i)].append(book(j, sc, q, s, ret, "risk")[0])
                day[(b, "rand", i)].append(book(j, sc, q, s, ret, "rand", rng, ls)[0])
                day[(b, "no5", i)].append(book(j, sc, q, s, ret, keep=~j["coin"].isin(top5).to_numpy())[0])
                if q == 0.05:
                    ics.append(f"{kind} IC {rank_ic(j, sc, ret):+.3f}")
                print(f"  seed {seed} {b:5s}: {d.mean() * 100:+.3f}% a day, long {ls:.2f}", end="")
            print(" | " + " ".join(ics))
    print("== pooled (rule: avg4 >= 5/7 folds > 0, CI > 0, above risk and rand; pooled >= base; seed spread smaller)")
    for b in BOOKS:
        for k in kinds:
            per_fold = [pd.concat([day[(b, k, i)][f] for i in range(4)], axis=1).fillna(0.0).mean(1)
                        for f in range(len(folds))]
            v = pd.concat(per_fold)
            lo, hi = boot_ci(v.to_numpy())
            seeds = [pd.concat(day[(b, k, i)]).mean() * 100 for i in range(4)]
            print(f"  {b:5s} {k:5s} avg4 {v.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
                  f"{sum(f.mean() > 0 for f in per_fold)}/{len(folds)} | seeds "
                  + " ".join(f"{x:+.3f}" for x in seeds) + f" sd {np.std(seeds, ddof=1):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
