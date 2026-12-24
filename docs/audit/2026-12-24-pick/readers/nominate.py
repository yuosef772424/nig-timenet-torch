"""Information (owner 2026-12-24: several models as nominators, the owner chooses): the buys PANEL, IR and MASTER propose at 00:00 UTC,
2023-01-08 .. 2026-06-08, every day judged by a model that had not seen it. ``python nominate.py ROOT SCORES.npz PANEL.parquet IR.parquet``
(the recorded walk-forward forecasts, mean of two seeds). % a trade after 0.16 % of cost; ``less``: less the mean of all coins the model
judges, over the same time. 8 h: in at 00:00, the models' own horizon. 5 days: in at 04:00, out after five days or at 3 ATR, funding paid."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[2] / "2026-12-24-entry-filters" / "readers"), "lab/xs"]
import entry_filters as E  # noqa: E402
import xs_pick as K  # noqa: E402

X, W = E.X, E.W
root = Path(sys.argv[1])
m = X.load(str(root))
sig = W.load_scores(sys.argv[2], X.universe(m))[0]["MASTER"]
first, last = pd.Timestamp("2023-01-08"), pd.Timestamp("2026-06-08")
rows = {n: pd.read_parquet(f) for n, f in zip(("panel", "ir"), sys.argv[3:5], strict=True)}
rows = {n: d[d["end_time"].dt.hour == 0] for n, d in rows.items()}
mu = {n: d.pivot(index="end_time", columns="coin", values="mu").reindex(index=sig.index, columns=sig.columns) for n, d in rows.items()}
y = rows["ir"].pivot(index="end_time", columns="coin", values="y_ret").reindex(index=sig.index, columns=sig.columns) * 100
top = {n: v.rank(axis=1, ascending=False).le(v.notna().sum(axis=1) * .05 + .5, axis=0) for n, v in {**mu, "master": sig}.items()}
wide = {n: v.rank(axis=1, ascending=False).le(v.notna().sum(axis=1) * .2, axis=0) for n, v in {**mu, "master": sig}.items()}
old, everyone = mu["ir"].notna(), sig.notna()
both = wide["panel"] & wide["ir"]
anyone = top["master"] | top["panel"] | top["ir"]
picks = {"any of the three, top 5 %": (anyone, everyone), "PANEL top 5 %": (top["panel"], old), "IR top 5 %": (top["ir"], old), "MASTER top 5 %": (top["master"], everyone),
         "in the top fifth of PANEL and IR": (both, old), "in the top fifth of all three": (both & wide["master"], old),
         "PANEL top 5 % and MASTER top fifth": (top["panel"] & wide["master"], old),
         "IR top 5 % and MASTER top fifth": (top["ir"] & wide["master"], old),
         "MASTER top 5 % and top fifth of PANEL or IR": (top["master"] & (wide["panel"] | wide["ir"]), everyone)}


def trades(keep):
    w = keep.astype(float).div(keep.sum(axis=1).clip(lower=1), axis=0)
    e = K.entries(w, w, m, first)
    t = K.results(e[e["day"] <= last], m, root)[1]
    return t[t["whole"]].assign(net=lambda t: t["net"] * 100)


def line(net, base):
    over = (net - base.reindex(net.index)).dropna()
    b = np.random.default_rng(0)                                   # blocks of 20 days with a trade
    k = [over.to_numpy()[(b.integers(0, len(over) - 20, len(over) // 20)[:, None] + np.arange(20)).ravel()].mean() for _ in range(2000)]
    year = " ".join(f"{v:+.2f}" for v in net.groupby(net.index.year).mean())
    return f"{net.mean():+.2f} by year {year} | less {over.mean():+.2f} [{np.quantile(k, .05):+.2f}, {np.quantile(k, .95):+.2f}]"


span = (sig.index >= first) & (sig.index <= last)
base = {id(s): trades(s).groupby("day")["net"].mean() for s in (old, everyone)}
for name, (keep, of) in picks.items():
    keep, t = keep & of, trades(keep & of)
    book = t.groupby("day")["net"].mean().reindex(sig.index[span]).fillna(0).cumsum() / 500
    fall = 100 * (1 - (1 + book) / (1 + book).cummax()).max()      # a fifth of the capital a day, each day booked whole
    print(f"{name:44s} {len(t) / span.sum():4.1f} a day | 5 days: win {100 * (t['net'] > 0).mean():.0f} % net {line(t.groupby('day')['net'].mean(), base[id(of)])} | largest fall {fall:.0f} %")
    if of is old:
        v = y.where(keep & old)[span] - .16
        hit = 100 * (v > 0).sum().sum() / v.notna().sum().sum()
        print(f"{'':44s}            |   8 h : win {hit:.0f} % net {line(v.mean(axis=1).dropna(), (y.where(old)[span] - .16).mean(axis=1))}")
print("all coins, 5 days:", {n: round(float(base[id(s)].mean()), 2) for n, s in (("PANEL and IR", old), ("MASTER", everyone))},
      "| 8 h:", round(float((y.where(old)[span] - .16).mean(axis=1).mean()), 2))
