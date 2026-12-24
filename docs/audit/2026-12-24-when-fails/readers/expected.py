"""Round WHENFAILS, amendment 1 (../PREREGISTERED.md): the EXPECTED yardstick and three checks.
``python expected.py ROOT SCORES.npz CACHE`` from the repository root; CACHE is written by ``whenfails.py``."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import whenfails as W  # noqa: E402

B, X, R, H = W.B, W.X, W.R, W.H
FOUR = W.SPANS["four years"]


def class_mean(part: np.ndarray, risk: np.ndarray, u: np.ndarray, n: int = 10) -> np.ndarray:
    """Per day and tenth of ``risk``: the mean of ``part`` over the other coins of the class."""
    r = pd.DataFrame(np.where(u, risk, np.nan)).rank(axis=1, pct=True, method="first").to_numpy()
    c, out = np.ceil(r * n), np.full(part.shape, np.nan)
    for g in range(1, n + 1):
        k = c == g
        s, cnt = np.where(k, part, 0).sum(1, keepdims=True), k.sum(1, keepdims=True)
        out[k] = ((s - part) / np.maximum(cnt - 1, 1))[k]
    return out


def money(raw: pd.DataFrame, k: W.Market) -> pd.Series:
    return W.book_net(raw, k.m)


def one(args) -> tuple[str, dict]:
    name, sig, k, exp, risk, coin, day = args
    raw = B.weights(sig, k.m, k.uni, hold=1)
    t = W.trades(raw, k)
    t["net_exp"] = t["fair"] + t["side"] * exp[t["d"], t["j"]] + t["fund"] - W.FEE
    out = {c: W.day_sum(t, f"net_{c}", FOUR, raw.index) * 100 for c in ("gross", "fair", "exp")}
    long = t[t["side"] > 0]
    r = pd.Series(coin["maxmove30"].to_numpy()[long["d"], long["j"]], long.index).groupby(long["d"]).rank(pct=True, method="first")
    out["maxmove"] = W.contrast(long, np.select([r > 2 / 3, r <= 1 / 3], [1, 0], -1), "net_gross", raw.index)
    if name.startswith("RANDOM"):
        return name, out
    net = money(raw, k)
    out["net"] = net
    v = np.where(t["side"] > 0, -1.0, np.nan_to_num(risk["up"][t["d"], t["j"]], nan=-1))
    kept = money(W.drop_and_scale(raw, t, W.leg_flags(t, v, W.DROP) & (t["side"] < 0).to_numpy()), k)
    rng = np.random.default_rng(1)
    rand = sum(money(W.drop_and_scale(raw, t, W.leg_flags(t, rng.random(len(t)), W.DROP) & (t["side"] < 0).to_numpy()), k)
               for _ in range(10)) / 10
    out["short"] = (net, kept, kept - rand)
    return name, out


def fmt(x: pd.Series) -> str:
    v = x.dropna().to_numpy()
    lo, hi = W.ci95(v)
    return f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def by_state(net: pd.Series, v: pd.Series) -> str:
    """The book's real net, days in the top less the bottom third of the trailing year."""
    r = v.rolling(365, min_periods=120).rank(pct=True).loc[FOUR].reindex(net.loc[FOUR].index)
    x, a, b = net.loc[FOUR].to_numpy(), (r > 2 / 3).to_numpy(), (r <= 1 / 3).to_numpy()
    i = W.boot(x)
    d = np.nanmean(np.where(a, x, np.nan)) - np.nanmean(np.where(b, x, np.nan))
    s = np.std(np.nanmean(np.where(a, x, np.nan)[i], 1) - np.nanmean(np.where(b, x, np.nan)[i], 1))
    return f"{d:+.3f} (z {d / s:+.1f})"


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    sig, spread = W.load_scores(sys.argv[2], uni)
    risk, k = pd.read_pickle(sys.argv[3])["risk"], W.Market(m, uni)
    coin, day = W.conditions(m, uni)
    fwd = lambda d: sum(d.shift(-i).fillna(0.0) for i in range(H)).to_numpy()  # noqa: E731
    up, down = (k.over - k.over.clip(upper=W.SHOCK)), (k.over - k.over.clip(lower=-W.SHOCK))
    exp = class_mean(fwd(up), risk["up"], uni.to_numpy()) + class_mean(fwd(down), risk["down"], uni.to_numpy())
    exp = np.nan_to_num(exp)
    rng = np.random.default_rng(0)
    rand = {f"RANDOM{i}": pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni) for i in range(20)}
    every = {**sig, **{n: R.rules(m)[n].where(uni) for n in ("MOM30", "LOWVOL")}, **rand}
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(one, [(n, s, k, exp, risk, coin, day) for n, s in every.items()]))
    ran = {c: sum(res[n][c] for n in rand) / len(rand) for c in ("gross", "fair", "exp")}
    res["RANDOM mean"] = ran
    late = W.SPANS["2024-26"]
    print("% a day, returns over the basket, a full round trip charged; CI95\n")
    for n in [*sig, "MOM30", "LOWVOL", "RANDOM mean"]:
        o, s = res[n], late if n == "DIRECTW" else FOUR
        g, e = o["gross"].loc[s], o["exp"].loc[s]
        print(f"{n:12s}{'(2024-26)' if n == 'DIRECTW' else '':10s} money {fmt(g)}  EXPECTED {fmt(e)}  money-EXPECTED {fmt(g - e)}  "
              f"EXPECTED-RANDOM {fmt(e - ran['exp'].loc[s])}")
        print(f"{'':22s} by half: money " + " ".join(f"{o['gross'].loc[W.SPANS[h]].mean():+.3f}" for h in ("2022-24", "2024-26"))
              + "  EXPECTED " + " ".join(f"{o['exp'].loc[W.SPANS[h]].mean():+.3f}" for h in ("2022-24", "2024-26")))
    gap = {n: abs((res[n]["gross"] - res[n]["exp"]).mean()) for n in ("RANDOM mean", "LOWVOL")}
    print("\nYARDSTICK:", "VALID" if max(gap.values()) <= 0.010 else "NOT VALID", {n: round(float(v), 4) for n, v in gap.items()})
    print("\n(a) longs, largest move of 30 days, top less bottom third, bp a trade, four years / 2022-24 / 2024-26")
    f = lambda c: " / ".join(f"{c[h]:+.0f}" for h in ("four years", "2022-24", "2024-26"))  # noqa: E731
    for n in ("MASTER", "OWNMSE", "DIRECT158", "MOM30"):
        print(f"  {n:10s} {f(res[n]['maxmove'])}")
    c = pd.DataFrame([res[n]["maxmove"] for n in rand])
    print(f"  RANDOM     {f(c.mean())}   highest of 20, four years: {c['four years'].max():+.0f}")
    fb = pd.Series(k.basket * 100, uni.index).loc[FOUR].rolling(5).sum()
    cut = pd.cut(fb, [-np.inf, -10, -3, 3, 10, np.inf])
    print("\n(b) real net of the book, % a day, by the basket's move over the five days up to and with that day (known only afterwards)")
    print(pd.DataFrame({"days": cut.value_counts(sort=False), **{n: res[n]["net"].loc[FOUR].groupby(cut, observed=False).mean()
                                                                   for n in ("MASTER", "OWNMSE", "DIRECT158")}}).round(3).to_string())
    print("    real net by the state known before, top less bottom third")
    for n in ("MASTER", "OWNMSE", "DIRECT158"):
        net = res[n]["net"].reindex(uni.index)
        st = {**day, "disagreement": spread[n].where(uni).mean(axis=1), "own20": net.shift(1).rolling(20).mean()}
        print(f"  {n:10s}", "  ".join(f"{a} {by_state(net.dropna(), v)}" for a, v in st.items()))
    print("\n(c) SHORT-ONLY SQUEEZE, net % a day (hypothesis only)")
    for n in ("MASTER", "OWNMSE", "DIRECT158"):
        b, q, d = res[n]["short"]
        print(f"  {n:10s} " + "  ".join(f"{h}: {b.loc[s].mean():+.3f} -> {q.loc[s].mean():+.3f}" for h, s in W.SPANS.items())
              + f"   less random drops {fmt(d.loc[FOUR])}")


if __name__ == "__main__":
    main()
