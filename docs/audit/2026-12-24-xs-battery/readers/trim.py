"""Owner's question 2026-12-24, information and no rule: is the book still above 0 without the best and the worst 5 % of its
trades, of its coins, of its days? ``python trim.py ROOT RUNS`` from the checkout's root. A trade is one coin of one day's
decision, held five days, with the weight the book gives it, after 0.16 % and funding. The same cuts on 20 random signals."""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_battery as T  # noqa: E402
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402

CUT = 0.05
G: dict = {}


def trim(v: np.ndarray, low: float = CUT, high: float = CUT, by: np.ndarray | None = None) -> np.ndarray:
    """``v`` without its worst ``low`` and best ``high`` share, ordered by ``by`` (default: itself)."""
    o = np.argsort(v if by is None else by, kind="stable")
    return v[o[round(len(v) * low):len(v) - round(len(v) * high)]]


def cuts(v: np.ndarray, by: np.ndarray | None = None) -> dict:
    return {"all": v, "both cut": trim(v, by=by), "best cut only": trim(v, 0, CUT, by), "worst cut only": trim(v, CUT, 0, by)}


def one(sig: pd.DataFrame) -> dict:
    m, uni = G["m"], G["uni"]
    w = B.weights(sig, m, uni, hold=1).loc[T.BOTH].to_numpy()
    k = w != 0
    r = (np.sign(w) * G["hold"] - 2 * B.COST)[k]
    money = np.abs(w[k]) / B.HOLD * r * 100                        # % of capital
    good = np.isfinite(r)
    r, money, side = r[good] * 100, money[good], np.sign(w[k][good])
    out, days = {}, len(w)
    for name, s in (("trades", side != 0), ("long trades", side > 0), ("short trades", side < 0)):
        for c, v in cuts(r[s]).items():
            out[name, c] = {"n": len(v), "net a trade %": v.mean(), "median %": np.median(v), "hit %": (v > 0).mean() * 100}
        for c, v in cuts(money[s], r[s]).items():                  # the same trades, in the money of the book
            out[name, c]["% of capital a day"] = v.sum() / days
    full = B.weights(sig, m, uni)
    p = B.pnl(full, m).loc[T.BOTH]
    coin = (full * G["ret"] - full * m["fund"]).loc[T.BOTH].sum() - full.diff().abs().loc[T.BOTH].sum() * B.COST
    for c, v in cuts(coin[full.loc[T.BOTH].ne(0).any()].to_numpy() * 100).items():
        out["coins", c] = {"n": len(v), "hit %": (v > 0).mean() * 100, "% of capital a day": v.sum() / days}
    n = p["net"].to_numpy() * 100
    win, lose = n[n > 0], n[n <= 0]
    rows = cuts(n) | {"5 % of the winning and of the losing days, the largest":
                      np.concatenate([trim(win, 0, CUT), trim(lose, CUT, 0)])}
    rng = np.random.default_rng(0)
    rand = [np.concatenate([rng.permutation(q)[round(len(q) * CUT):] for q in (win, lose)]).mean() for _ in range(1000)]
    for c, v in rows.items():
        out["days", c] = {"n": len(v), "hit %": (v > 0).mean() * 100, "net a day of those left %": v.mean(), "sum %": v.sum()}
    out["days", "5 % of each kind at random"] = {"net a day of those left %": np.mean(rand), "lowest": min(rand)}
    for y in (0.01, 0.02, 0.03, 0.04, 0.05, 0.10):
        out["days", f"both cut at {y:.0%}"] = {"n": len(trim(n, y, y)), "net a day of those left %": trim(n, y, y).mean()}
    return out


def rand(i: int) -> dict:
    u = G["uni"]
    return one(pd.DataFrame(np.random.default_rng(1000 + i).normal(size=u.shape), u.index, u.columns).ewm(span=20).mean())


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    fund = m["fund"][::-1].rolling(B.HOLD, min_periods=1).sum()[::-1]
    px = m["px"].ffill()                                           # a coin that stops trading is closed at its last price
    G.update(m=m, uni=uni, ret=(m["px"].shift(-1) / m["px"] - 1).fillna(0.0),
             hold=(px.shift(-B.HOLD) / px - 1 - fund).loc[T.BOTH].to_numpy())
    sig = {k: E.mean_rank(E.seeds(Path(sys.argv[2]) / f, uni, n, i)) for k, (f, n, i) in T.ARMS.items() if k in T.HALVES}
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ex:
        a, b = ex.map(one, sig.values()), ex.map(rand, range(20))
        got, rnd = dict(zip(sig, a, strict=True)), list(b)
    fmt = {"float_format": lambda v: f"{v:.3f}"}
    for k, v in got.items():
        print(f"\n{k}\n" + pd.DataFrame(v).T.to_string(**fmt))
    r = pd.concat([pd.DataFrame(x).T for x in rnd], keys=range(20))
    print("\nRANDOM, mean of 20\n" + r.groupby(level=[1, 2], sort=False).mean().to_string(**fmt))
    print("\nRANDOM, highest of 20\n" + r.groupby(level=[1, 2], sort=False).max().to_string(**fmt))


if __name__ == "__main__":
    main()
