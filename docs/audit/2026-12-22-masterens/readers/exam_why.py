"""After the exam's one reading: where the edge went on the sealed coins, and how far the number is from what step 1
promised. Information; the verdict stays. ``python exam_why.py ROOT_ALL RUNS SCORES`` from the repository root."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_exam as Q  # noqa: E402
import xs_fetch  # noqa: E402
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402


def main() -> None:
    root, runs, keep = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    m, uni, _, x, y = R.prepare(root, Path("."), holdout=True)
    sealed = set(json.loads(xs_fetch.HOLDOUT.read_text())["sealed"])
    shut = np.array([c in sealed for c in uni.columns])
    if not keep.exists():
        xs_official.fetch("master", root)
        mk = M.market({k: v.loc[:, ~shut] for k, v in m.items()}, uni.loc[:, ~shut])
        x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
        x[~np.isfinite(x)] = np.nan
        one = [Q.scores(x, uni.to_numpy(), ~shut, uni.index, runs, s, "cuda" if torch.cuda.is_available() else "cpu")
               for s in E.SEEDS]
        np.savez_compressed(keep, s=np.stack(one).astype(np.float32), coins=uni.columns.to_numpy(str))
    one = np.load(keep)["s"]
    sig = E.mean_rank([pd.DataFrame(s, uni.index, uni.columns).where(uni).rank(axis=1, pct=True) for s in one])
    ret = m["px"].shift(-1) / m["px"] - 1
    five = (m["px"].shift(-5) / m["px"] - 1).where(uni)
    five = five.sub(five.mean(axis=1), axis=0) * 100
    qv = m["qv"].rolling(30, min_periods=25).median().where(uni).rank(axis=1, pct=True)
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(uni).rank(axis=1, pct=True)
    age = m["c"].notna().cumsum().where(uni)
    new = slice(X.HOLDOUT, None)
    for name, part, span, share in (("sealed, four years", shut, Q.FOUR, 0.2), ("open, four years", ~shut, Q.FOUR, 0.2),
                                    ("open, four years, 10 %", ~shut, Q.FOUR, 0.1), ("open, new days", ~shut, new, 0.1),
                                    ("sealed, new days", shut, new, 0.2)):
        u = uni & part
        w = B.weights(sig, m, u, share)
        net, g = B.pnl(w, m)["net"].loc[span], (w * ret.fillna(0.0)).loc[span]
        r = sig.where(u).rank(axis=1, pct=True).loc[span]
        ten, f = np.ceil(r * 10).to_numpy(), five.loc[span].to_numpy()
        coin = (w * ret.fillna(0.0) - w * m["fund"]).loc[span].sum() * 100
        print(f"\n== {name}: coins a day {u.loc[span].sum(axis=1).mean():.1f}",
              {k: round(v, 3) for k, v in E.line(net).items()})
        print("rank IC", round(B.rank_ic(sig.where(u), y).loc[span].mean(), 4), "| long, short before cost",
              [round(g.where(w.loc[span] * s > 0).sum(axis=1).mean() * 100, 3) for s in (1, -1)],
              "| mean rank of turnover, volatility; median age",
              [round(float(np.nanmean(v.where(u).loc[span].to_numpy())), 2) for v in (qv, vol)],
              int(np.nanmedian(age.where(u).loc[span].to_numpy())))
        print("decile medians", [round(float(np.nanmedian(f[ten == d])), 2) for d in range(1, 11)])
        print("decile means  ", [round(float(np.nanmean(f[ten == d])), 2) for d in range(1, 11)])
        print("worst", coin.nsmallest(6).round(1).to_dict(), "best", coin.nlargest(6).round(1).to_dict(), flush=True)
    # the same book on random open sets: as many open coins a day as there are sealed ones
    rng, real = np.random.default_rng(0), B.pnl(B.weights(sig, m, uni & shut, 0.2), m)["net"].loc[Q.FOUR].mean() * 100
    want = (uni & shut).loc[Q.FOUR].sum(axis=1).mean() / (uni & ~shut).loc[Q.FOUR].sum(axis=1).mean()
    free, got = np.flatnonzero(~shut), []
    for _ in range(60):
        k = np.zeros(len(shut), bool)
        k[rng.choice(free, int(round(want * len(free))), replace=False)] = True
        got.append(B.pnl(B.weights(sig, m, uni & k, 0.2), m)["net"].loc[Q.FOUR].mean() * 100)
    got = np.array(got)
    print(f"\n60 random open sets of the same size: mean {got.mean():.3f}, sd {got.std():.3f}, lowest {got.min():.3f}; "
          f"share at or below the sealed coins' {real:.3f}: {(got <= real).mean():.2f}")


if __name__ == "__main__":
    main()
