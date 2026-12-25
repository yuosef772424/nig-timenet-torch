"""Round LOSS080, amendment 5: do MASTER's and MANY's views of the market hold different information?
``python -W ignore .../view_read.py main CACHE.pkl RUNS MASTER_DIR`` or ``... early ROOT RUNS`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers", "docs/audit/2026-12-25-loss080/readers"]
import bad_read as Q  # noqa: E402

mode = sys.argv[1]
if mode == "early":
    import earlier  # noqa: E402,F401  (moves the folds to 2021Q3 .. 2022Q2)
import tilt_read as T  # noqa: E402


def partial(a: pd.Series, b: pd.Series, out: pd.DataFrame, block: int = 10, draws: int = 2000) -> str:
    """The rank correlation of a and b with the columns of ``out`` taken out of both, fitted again in every draw."""
    m = pd.concat([a, b, out], axis=1).dropna().rank().to_numpy()
    m = (m - m.mean(0)) / m.std(0)

    def one(v: np.ndarray) -> float:
        w = np.linalg.pinv(np.corrcoef(v.T))
        return -w[0, 1] / np.sqrt(w[0, 0] * w[1, 1])
    rng, n = np.random.default_rng(0), len(m)
    i = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    lo, hi = np.quantile([one(m[k]) for k in i], [0.025, 0.975])
    return f"{one(m):+.3f} [{lo:+.3f}, {hi:+.3f}]"


if mode == "main":
    c = pd.read_pickle(sys.argv[2])
    m, uni, days = c["m"], c["uni"], c["buy"].index
    gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
    risk, halves = c["risk"].loc[days], {"all": slice(None), **Q.HALVES}
else:
    import xs_data as X
    m = X.load(sys.argv[2])
    uni = X.universe(m)
    move = 100 * (m["px"].shift(-5) / m["px"] - 1).where(uni)
    days = uni.loc["2021-07-01":"2022-06-30"].index
    gain = {"buy": move.loc[days] - 0.16, "sell": -move.loc[days] - 0.16}
    risk, Q.DROP, halves = pd.DataFrame(0.0, days, uni.columns), 0.0, {"all": slice(None)}
ok = gain["buy"].notna() & gain["sell"].notna()
market, half = gain["buy"].where(ok).mean(axis=1), pd.Series(0.5, days)
up, level, sig = {}, {}, {}
for arm in ("masterabs", "manyabs"):
    z, mid, have = T.runs_of(Path(sys.argv[3]), arm, 24, uni)
    print(arm, have)
    up[arm] = sum((v.gt(k, axis=0).where(v.notna())).mean(axis=1) for v, k in zip(z, mid, strict=True)).loc[days] / len(z)
    level[arm] = sum(v.mean(axis=1) - k for v, k in zip(z, mid, strict=True)).loc[days] / len(z)
    sig[arm] = sum(v.rank(axis=1, pct=True) for v in z).loc[days] / len(z)
a, b = level["masterabs"], level["manyabs"]
r = m["c"].pct_change(fill_method=None)
w, btc = r.where(uni).mean(axis=1), r["BTCUSDT"]
cond = pd.DataFrame({**{f"market {k} d": w.rolling(k).sum() for k in (1, 5, 20, 60)}, **{f"spread {k} d": w.rolling(k).std() for k in (20, 60)},
                     **{f"BTC {k} d": btc.rolling(k).sum() for k in (5, 20)}, "breadth": (r > 0).where(uni & r.notna()).mean(axis=1)}).loc[days]
print("\n1. rank correlation with the market's next five days")
print("the two views with each other:", *(f"{h} {a.loc[s].corr(b.loc[s], method='spearman'):+.2f}" for h, s in halves.items()))
for name, x, out in (("MASTER", a, None), ("MANY", b, None), ("MASTER, MANY taken out", a, b), ("MANY, MASTER taken out", b, a), ("MASTER, conditions taken out", a, cond), ("MANY, conditions taken out", b, cond),
                     ("mean of the two views", a.rank() + b.rank(), None)):
    print(f"{name:30}", *(f"{h} {partial(x.loc[s], market.loc[s], pd.DataFrame(index=x.loc[s].index) if out is None else out.loc[s])}" for h, s in halves.items()))
print("what the views are made of (rank correlation)\n" + pd.DataFrame({"MASTER": cond.corrwith(a, method="spearman"), "MANY": cond.corrwith(b, method="spearman"), "market next": cond.corrwith(market, method="spearman")}).round(2).T.to_string())

fa, fb = up["masterabs"], up["manyabs"]
same, both = (fa - 0.5) * (fb - 0.5) > 0, (fa + fb) / 2
s = sig["masterabs"]
books = {"TILT": T.book(s, fa, gain, ok, risk), "BOTH": T.book(s, both, gain, ok, risk), "AGREE": T.book(s, both.where(same, 0.5), gain, ok, risk), "FIXED": T.book(s, half, gain, ok, risk)}
if mode == "main":
    books["recorded"] = T.book(Q.scores(sys.argv[4], uni)[0].loc[days], half, gain, ok, risk)
j, rows = a.notna() & b.notna() & market.notna(), {}
for k, x in books.items():
    x = x[j]
    rows[k] = {**{h: x.loc[v].mean() for h, v in halves.items()}, "spread": x.std(), "days lost %": 100 * (x < 0).mean(), "longest": Q.in_runs(x)[1], "worst run": Q.runs(x)["sum"].min()}
t = pd.DataFrame(rows).T
print(f"\n2. MASTER's order, % a trade; the arms agree on {100 * same[j].mean():.0f} % of days\n" + t.round(2).to_string())
say = pd.Series(np.select([same & (fa > 0.5), same], ["both up", "both down"], np.where(fa > fb, "MASTER up, MANY down", "MASTER down, MANY up")), days)
print(pd.DataFrame({"days": market[j].groupby(say).size(), "market next five days": market[j].groupby(say).mean(), "share of days up %": 100 * (market[j] > 0).groupby(say).mean(),
                    **{h: market[j].loc[v].groupby(say).mean() for h, v in halves.items() if h != "all"}}).round(2).to_string())
if mode == "main":
    e = t.loc["AGREE"]
    print("AGREE on these days:", "good" if all(e[h] > t.loc["recorded", h] for h in Q.HALVES) and e["worst run"] >= 2 * t.loc["recorded", "worst run"] else "NOT of use")
else:
    print("AGREE on the earlier days:", "good" if t.loc["AGREE", "all"] > t.loc["FIXED", "all"] else "NOT of use")

print("\n3. where (information): rank correlation of the view with the market")
sp, tr = cond["spread 20 d"], cond["market 20 d"]
cells = {"calm": sp <= sp.median(), "wild": sp > sp.median(), "market fell 20 d": tr <= 0, "market rose 20 d": tr > 0}
out = {}
for n, x in (("MASTER", a), ("MANY", b)):
    d = (x - x.median()).abs()
    out[n] = {k: x[v & j].corr(market[v & j], method="spearman") for k, v in {**cells, "weak view": d <= d.median(), "strong view": d > d.median()}.items()}
    for k in (1, 2, 3, 5, 10, 20):
        y = (m["px"].shift(-k) / m["px"] - 1).where(uni).mean(axis=1).loc[days]
        y = y.where(y.index + pd.Timedelta(days=k) < pd.Timestamp("2026-07-01" if mode == "main" else "2022-07-06"))
        out[n][f"{k} d"] = x.corr(y, method="spearman")
print(pd.DataFrame(out).T.round(2).to_string())
