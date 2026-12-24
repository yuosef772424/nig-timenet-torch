"""TRENDSIDE (PREREGISTERED.md): MASTER's legs leaned with the market's trend. ``python trendside.py ROOT RUNS OUT`` from the checkout's root."""
import json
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

FEES, DAYS, G = {"0.16 %": 0.0008, "0": 0.0}, (20, 30, 60, 90), {}


def parts(w: pd.DataFrame) -> pd.DataFrame:
    p = B.pnl(w.rolling(B.HOLD, min_periods=1).mean(), G["m"], 1.0).loc[T.BOTH]
    return pd.DataFrame({"made": p["gross"] + p["fund"], "turn": -p["cost"]})


def lean(name: str, s, k: float) -> pd.DataFrame:
    """The day's new longs x (1 + k s), its new shorts x (1 - k s)."""
    one = G["one"][name]
    s = pd.Series(s, one.index) * k
    return one.clip(lower=0).mul(1 + s, axis=0) + one.clip(upper=0).mul(1 - s, axis=0)


def moved(job: tuple) -> pd.DataFrame:
    name, shift = job
    s = G["s"].copy()
    s.loc[T.BOTH] = np.roll(s.loc[T.BOTH].to_numpy(), shift)
    return parts(lean(name, s, 0.5))


def sharpe(x) -> float:
    return float(x.mean() / x.std() * 365 ** 0.5)


def gap(a: pd.Series, b: pd.Series) -> dict:
    """a less b: the mean day and the Sharpe with CI95, 10-day blocks."""
    x, y, n, rng = a.to_numpy(), b.to_numpy(), len(a), np.random.default_rng(0)
    i = (rng.integers(0, n - 9, (4000, n // 10 + 1))[:, :, None] + np.arange(10)).reshape(4000, -1)[:, :n]
    d, u, v = (x - y)[i].mean(axis=1) * 100, x[i], y[i]
    r = (u.mean(axis=1) / u.std(axis=1) - v.mean(axis=1) / v.std(axis=1)) * 365 ** 0.5
    return {"net": [(x - y).mean() * 100, *np.quantile(d, [0.025, 0.975])], "sharpe": [sharpe(a) - sharpe(b), *np.quantile(r, [0.025, 0.975])]}


def trades(name: str, s: pd.Series) -> pd.DataFrame:
    """Each new five-day position with the same weight: its own return, funding paid, by side and trend."""
    m, one = G["m"], G["one"][name].loc[T.BOTH]
    y = (m["px"].shift(-B.HOLD) / m["px"] - 1 - m["fund"][::-1].rolling(B.HOLD, min_periods=1).sum()[::-1]).loc[T.BOTH]
    out, up = {}, s.loc[T.BOTH]
    for t, k in (("rising (s > 0)", up > 0), ("falling (s < 0)", up < 0), ("mixed (s = 0)", up == 0), ("all days", up == up)):
        for side, q in (("long", one > 0), ("short", one < 0), ("both", one != 0)):
            v = (np.sign(one) * y).where(q)[k].to_numpy().ravel()
            v = v[np.isfinite(v)] * 100
            out[f"{t}, {side}"] = {"days": int(k.sum()), "trades": len(v), "mean, fee 0": v.mean(), "mean, fee 0.16": v.mean() - 0.16, "hit %, fee 0.16": (v > 0.16).mean() * 100,
                                   "median, fee 0.16": np.median(v) - 0.16, "win": v[v > 0.16].mean() - 0.16, "loss": v[v <= 0.16].mean() - 0.16}
    return pd.DataFrame(out).T


def main() -> None:
    root, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    m = X.load(root)
    uni = X.universe(m)
    basket = m["c"].pct_change(fill_method=None).where(uni).mean(axis=1)
    sign = {f"{d} days": np.sign(np.log1p(basket).rolling(d).sum()).fillna(0.0) for d in DAYS}
    s = sum(sign.values()) / len(sign)
    one = {k: B.weights(E.mean_rank(E.seeds(runs / T.ARMS[k][0], uni, T.ARMS[k][1], T.ARMS[k][2])), m, uni, hold=1) for k in ("MASTER", "OURS6")}
    G.update(m=m, one=one, s=s)
    hold = (m["px"].shift(-1) / m["px"] - 1).where(uni).mean(axis=1).loc[T.BOTH]
    res, daily = {"days by s": s.loc[T.BOTH].value_counts().sort_index().to_dict(), "basket a day by s": (hold.groupby(s.loc[T.BOTH]).mean() * 100).to_dict()}, {}
    shifts = np.random.default_rng(0).integers(30, len(hold) - 30, 200)
    with ProcessPoolExecutor(8, mp_context=get_context("fork")) as ex:
        copies = {k: list(ex.map(moved, [(k, int(h)) for h in shifts], chunksize=5)) for k in one}
    for name in one:
        books = {"PLAIN": lean(name, 0.0, 0), "LEAN": lean(name, s, 0.5), "ONLY": lean(name, s, 1.0), "against the trend": lean(name, -s, 0.5),
                 "always more longs": lean(name, 1.0, 0.5), "always more shorts": lean(name, -1.0, 0.5), **{f"LEAN by {k}": lean(name, v, 0.5) for k, v in sign.items()}}
        got = {k: parts(v) for k, v in books.items()}
        for f, c in FEES.items():
            net = {k: v["made"] - c * v["turn"] for k, v in got.items()}
            rows = {k: {**E.line(v), **{n: sharpe(v.loc[z]) for n, z in T.SPANS.items() if n != "four years"}, **{str(y): x * 100 for y, x in v.groupby(v.index.year).mean().items()},
                        "beta": np.polyfit(hold.reindex(v.index).fillna(0), v, 1)[0], "turnover": got[k]["turn"].mean()} for k, v in net.items()}
            fake = np.array([sharpe(v["made"] - c * v["turn"]) for v in copies[name]]) - sharpe(net["PLAIN"])
            d = {k: gap(net[k], net["PLAIN"]) for k in ("LEAN", "ONLY", "against the trend")}
            res[f"{name}, fee {f}"] = {"books": rows, "less PLAIN": d, "copies beaten": float((d["LEAN"]["sharpe"][0] > fake).mean()), "copies mean": fake.mean()}
            daily |= {f"{name}|{f}|{k}": v for k, v in net.items()}
            print(f"\n== {name}, fee {f}\n" + pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
            for k, v in d.items():
                print(f"{k} less PLAIN: " + ", ".join(f"{a} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for a, x in v.items()))
            print("moved copies beaten by LEAN", round(res[f"{name}, fee {f}"]["copies beaten"], 3), "their mean rise of Sharpe", round(fake.mean(), 3), flush=True)
    t = {k: trades(k, s) for k in one}
    for k, v in t.items():
        print(f"\n== five-day trades of {k}, own return, %\n" + v.to_string(float_format=lambda x: f"{x:.3f}"))
    res["trades"] = {k: v.T.to_dict() for k, v in t.items()}
    print("\ndays by s", res["days by s"], "\nbasket a day by s, %", {k: round(v, 3) for k, v in res["basket a day by s"].items()})
    a, o = res["MASTER, fee 0.16 %"], res["OURS6, fee 0.16 %"]
    b, rise, beaten = a["books"], a["less PLAIN"]["LEAN"]["sharpe"][0], a["copies beaten"]
    both = all(b["LEAN"][k] > b["PLAIN"][k] for k in ("2022-24", "2024-26"))
    if a["less PLAIN"]["LEAN"]["net"][1] > 0 and both and beaten >= 0.95:
        v = "HELPS"
    elif both and beaten >= 0.9 and o["less PLAIN"]["LEAN"]["sharpe"][0] > 0:
        v = "PROMISING"
    else:
        v = "NO" if rise <= 0 or beaten < 0.8 else "UNDECIDED"
    print("\nVERDICT:", v)
    res["verdict"] = v
    (out / "trendside.json").write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame(daily).assign(basket=hold, s=s).to_parquet(out / "daily.parquet")


if __name__ == "__main__":
    main()
