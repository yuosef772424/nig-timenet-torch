"""Owner's question 2026-12-24, information and no rule: the cut of ``trim.py`` on the leading model of every stage since
panel-001, each with the book it was judged by. ``python trim_history.py ROOT RUNS READERS OUT`` from the checkout's root
(READERS: ``docs/audit/2026-12-06-mx-real-4h/readers``). A stage gives trades (time, coin, side, w, r); ``r`` is the move of
the held coin, a day is the weighted mean of its trades, seeds that were judged apart are averaged by day. Placebo: the
same sides and counts at the same times on random coins (20 draws)."""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, RUNS, READERS, OUT = sys.argv[1:5]
sys.path[:0] = [READERS, "lab/xs"]
OLD = f"{RUNS}/nig_timenet_runs (1)"
TAKER, CUT, DRAWS = 0.0016, 0.05, 20


def tables(folders: list[str], name: str, columns: list[str] | None = None) -> list[pd.DataFrame]:
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda d: pd.read_parquet(f"{d}/{name}.parquet", columns=columns), folders))


def folds(out: str, seed: int, n: int = 7) -> list[str]:
    return [f"{out}/fold_{k:03d}_seed_{seed}" for k in range(n)]


def ends(v: np.ndarray, t: np.ndarray, share: float) -> np.ndarray:
    """+1 / -1 for the best and the worst round(share x n) rows of each time."""
    g = pd.Series(v).groupby(t)
    n, k = g.transform("size"), g.transform("size").mul(share).round().clip(lower=1)
    rank = g.rank(method="first")
    return np.where(rank > n - k, 1.0, np.where(rank <= k, -1.0, 0.0))


def price(coins: list[str]) -> pd.DataFrame:
    def one(c: str) -> pd.Series:
        p = pd.read_parquet(f"{ROOT}/raw4h/{c}.parquet", columns=["t", "c"]).drop_duplicates("t")
        return pd.Series(p["c"].to_numpy(float), pd.to_datetime(p["t"], unit="ms") + pd.Timedelta("4h"), name=c)
    with ThreadPoolExecutor(8) as ex:
        return pd.concat(list(ex.map(one, coins)), axis=1).sort_index()


def at(x: pd.DataFrame, t: pd.Series, coin: pd.Series) -> np.ndarray:
    i, j = x.index.get_indexer(t), x.columns.get_indexer(coin)
    v = x.to_numpy()[i, j].astype(float)
    v[(i < 0) | (j < 0)] = np.nan
    return v


# ---- one function a stage: [(trades with every candidate row, own cost a round trip)], one entry a seed judged apart
def neutral(folders: list[str]) -> pd.DataFrame:
    f = pd.concat(tables(folders, "panel_frame_test", ["time", "coin", "mu", "y_ret"])).dropna()
    return f.assign(side=ends(f["mu"].to_numpy(), f["time"].to_numpy(), 0.2), w=1.0, r=f["y_ret"])


def long_book(out: str, seed: int) -> pd.DataFrame:
    c = ["end_time", "coin", "mu", "y_ret"]
    va, te = (tables(folds(out, seed), f"battery_table_{k}", c) for k in ("val", "test"))
    f = pd.concat([b.assign(side=(b["mu"] >= np.quantile(a["mu"], 0.9)) * 1.0) for a, b in zip(va, te, strict=True)])
    return f.rename(columns={"end_time": "time"}).assign(w=1.0, r=f["y_ret"])


def panel_flat() -> list:
    return [neutral([f"{OLD}/panel-001/train/relative_rank_loss_center_s{s}"]) for s in (0, 1)]


def panel_neutral() -> list:
    return [neutral(folds(f"{OLD}/panel-rolling-001/out", s)) for s in (0, 1)]


def panel_long() -> list:
    return [long_book(f"{OLD}/panel-rolling-001/out", s) for s in (0, 1)]


def gru() -> list:
    return [long_book(f"{OLD}/rolling-ind-001/out_R_s{s}", s) for s in (0, 1)]


def ir() -> list:
    return [long_book(f"{OLD}/rolling-ind-001/out_IR_s{s}", s) for s in (0, 1)]


def daily() -> list:
    return [long_book(f"{OLD}/dy1-vm-pk-def-001/out", s) for s in (0, 1)]


def market_back() -> list:
    """V1 (m3_readd.py). Its beta channel is lost with the runtime: beta is rebuilt from the 4 h prices of ROOT."""
    move = np.log(price([p.stem for p in sorted(Path(f"{ROOT}/raw4h").glob("*.parquet"))])).diff()
    mkt = move.mean(axis=1)
    roll = {"window": 180, "min_periods": 60}
    beta = move.rolling(**roll).cov(mkt).div(mkt.rolling(**roll).var(), axis=0).clip(0.0, 3.0)
    out, c = [], ["end_time", "coin", "mu", "y_ret"]
    for s in (0, 1):
        got = {}
        for k in ("val", "test"):
            a, m = (tables(folds(o, s), f"battery_table_{k}", c) for o in
                    (f"{OLD}/rolling-ind-001/out_R_s{s}", f"{OLD}/rolling-mres-001/out_s{s}"))
            got[k] = []
            for x, y in zip(a, m, strict=True):
                t = x.merge(y[["coin", "end_time", "mu"]].rename(columns={"mu": "res"}), on=["coin", "end_time"])
                b = np.nan_to_num(at(beta, t["end_time"], t["coin"]), nan=1.0)
                got[k].append(t.assign(score=t["res"] + b * t.groupby("end_time")["mu"].transform("mean")))
        f = pd.concat([b.assign(side=(b["score"] >= np.quantile(a["score"], 0.9)) * 1.0)
                       for a, b in zip(got["val"], got["test"], strict=True)])
        out.append(f.rename(columns={"end_time": "time"}).assign(w=1.0, r=f["y_ret"]))
    return out


def modular(runs: list[tuple[str, int]], names: list[str], book: str) -> pd.DataFrame:
    """The books of the decision margin (books_side.py), seeds averaged before the cut, 5 bars, less the bar's mean."""
    from books_r11 import margin
    from books_side import sides
    from edge import fwd
    from forest_merges import centred
    from read_r5 import load
    out = []
    for fold in names:
        with ThreadPoolExecutor(8) as ex:
            tabs = list(ex.map(lambda o, f=fold: load(f"{RUNS}/{o[0]}/{f}_seed_{o[1]}"), runs))
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[["time", "coin"]])
        m = np.mean([pd.Series(margin(t), pd.MultiIndex.from_frame(t[["time", "coin"]])).reindex(idx) for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(["time", "coin"])["y_close_difficulty"].reindex(idx) for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        out.append(pd.DataFrame({"time": ts, "coin": j["coin"], "side": sides(m, ts, book), "r": centred(fwd(j, 5), ts),
                                 "w": np.clip(s.mean() / s, 0.2, 5.0)}))
    return pd.concat(out)


SEVEN = [f"fold_{k:03d}" for k in range(7)]
Y365 = [(f"modular-rolling-y365{a}-001/out", s) for a, ss in (("", (0, 1)), ("b", (2, 3)), ("c", (4, 5)), ("d", (6, 7)))
        for s in ss]


def w2() -> list:
    return [modular([(f"modular-rolling-w2{a}-001/out", s)], SEVEN, "base") for a, ss in (("", (0, 1)), ("b", (2, 3)))
            for s in ss]


def y365() -> list:
    return [modular([k], SEVEN, "split") for k in Y365[:4]]


def e8() -> list:
    return [modular(Y365, SEVEN, "split")]


def wd() -> list:
    return [modular([("modular-rolling-y365wd-001/stack/out", s) for s in range(8)], SEVEN, "split")]


def wd_live() -> list:
    return [modular([("modular-rolling-y365live7wd-001/out", s) for s in range(8)], ["fold_007"], "split")]


def sealed() -> list:
    f = pd.read_parquet(f"{RUNS}/logs_live/sealed_rows.parquet")
    s = np.exp(f["difficulty"])
    f["r"] = f["fwd"] - f.groupby("time")["fwd"].transform("mean") - f["f5"]
    return [f.assign(w=np.clip(s.mean() / s, 0.2, 5.0))]


def relative(out: str, seed: int, bars: int) -> pd.DataFrame:
    t = pd.concat(tables(folds(out, seed), "test_table", ["prediction_made_at", "asset", "y_close"]))
    t = pd.DataFrame({"time": pd.to_datetime(t["prediction_made_at"]).dt.tz_localize(None), "coin": t["asset"].astype(str),
                      "mu": t["y_close"]})
    px = price(sorted(t["coin"].unique()))
    t["r"] = at(px.shift(-bars) / px - 1, t["time"], t["coin"])
    vol = np.log(px).diff().rolling(42, min_periods=10).std().clip(0.002, 0.08)
    return t.assign(vol=at(vol, t["time"], t["coin"]))


def centred_gqa() -> list:
    f = relative(f"{RUNS}/rw-001/base", 0, 2)
    return [f.assign(side=ends(f["mu"].to_numpy(), f["time"].to_numpy(), 0.2), w=1.0)]


def direct() -> list:
    out = []
    for s in (0, 1, 2):
        f = relative(f"{RUNS}/direct-001/d2_s{s}", s, 5)
        out.append(f.assign(side=ends(f["mu"].to_numpy(), f["time"].to_numpy(), 1 / 23),
                            w=np.clip(f["vol"].mean() / f["vol"], 0.2, 5)))
    return out


STAGES = {
    "1 panel-001, neutral": (panel_flat, TAKER), "2 panel walk-forward, neutral": (panel_neutral, TAKER),
    "2 panel walk-forward, long": (panel_long, TAKER), "3 GRU one coin (R), long": (gru, TAKER),
    "4 IR, long": (ir, TAKER), "5 V1 residual + market, long": (market_back, TAKER),
    "6 daily panel pk-def, long": (daily, TAKER), "7 W2, base book": (w2, 0.0004), "8 Y365, split book": (y365, 0.0004),
    "9 e8 (eight seeds), E5": (e8, 0.0004), "10 WD, E5": (wd, 0.0004), "10 WD on 2026-06-24..09-25": (wd_live, 0.0004),
    "10 production, sealed 2026-10..12": (sealed, 0.0004), "11 centred GQA (RW control)": (centred_gqa, TAKER),
    "12 DIRECT depth 2": (direct, TAKER)}


# ---- the cuts
def trim(v: np.ndarray, low: float = CUT, high: float = CUT) -> np.ndarray:
    v = np.sort(v)
    return v[round(len(v) * low):len(v) - round(len(v) * high)]


def signed(n: np.ndarray) -> np.ndarray:
    """The days without the largest 5 % of the winning and the largest 5 % of the losing ones."""
    return np.concatenate([trim(n[n > 0], 0, CUT), trim(n[n <= 0], CUT, 0)])


def day_mean(t: pd.DataFrame, net: np.ndarray) -> pd.Series:
    d, w = t["day"].to_numpy(), t["w"].to_numpy()
    return pd.Series(w * net).groupby(d).sum() / pd.Series(w).groupby(d).sum()


def cut(parts: list[pd.DataFrame], cost: float) -> dict:
    net = [(p["side"] * p["r"]).to_numpy() - cost for p in parts]
    one, side = np.concatenate(net) * 100, np.concatenate([p["side"] for p in parts])
    per = [day_mean(p, n) * 100 for p, n in zip(parts, net, strict=True)]
    day = pd.concat(per, axis=1).mean(axis=1).sort_index()
    coin = sum((p["w"] * n / p.groupby("day")["w"].transform("sum")).groupby(p["coin"]).sum().reindex(COINS, fill_value=0)
               for p, n in zip(parts, net, strict=True)) / len(parts) / len(day) * 100
    coin, d = coin[coin != 0].to_numpy(), day.to_numpy()
    out = {"trade": one.mean(), "trade cut": trim(one).mean(), "coin cut": trim(coin).sum(), "day": d.mean(),
           "day cut": trim(d).mean(), "day signed cut": signed(d).mean(), "day best cut": trim(d, 0, CUT).mean()}
    for k, s in (("long", 1), ("short", -1)):
        v = one[side == s]
        out |= {f"{k} trade": v.mean() if len(v) else np.nan, f"{k} trade cut": trim(v).mean() if len(v) else np.nan}
    return out | {"_day": day}


def interval(x: np.ndarray, f, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    i = (rng.integers(0, len(x) - 4, (n, len(x) // 5 + 1))[:, :, None] + np.arange(5)).reshape(n, -1)[:, :len(x)]
    b = np.sort(x[i], axis=1)
    c = round(len(x) * CUT) if f else 0
    return tuple(np.quantile(b[:, c:len(x) - c].mean(axis=1), [0.05, 0.95]))


COINS = sorted({p.stem for p in Path(f"{ROOT}/raw4h").glob("*.parquet")})


def stage(name: str) -> tuple[str, dict, pd.Series]:
    make, own = STAGES[name]
    rows = [p.reset_index(drop=True) for p in make()]
    rows = [p[np.isfinite(p["r"]) & np.isfinite(p["w"])].sort_values("time", kind="stable").reset_index(drop=True) for p in rows]
    for p in rows:
        p["day"] = pd.to_datetime(p["time"]).dt.floor("D")
        p["coin"] = p["coin"].astype(str)
    global COINS
    COINS = sorted(set().union(*[p["coin"].unique() for p in rows]))
    real = [p[p["side"] != 0] for p in rows]
    a, tk = cut(real, own), cut(real, TAKER)
    day = a.pop("_day")
    x = day.to_numpy()
    lo, hi, clo, chi = *interval(x, False), *interval(x, True)
    rng, draws = np.random.default_rng(0), []
    codes = [p["time"].to_numpy().astype("int64") for p in rows]
    for _ in range(DRAWS):
        fake = []
        for p, c in zip(rows, codes, strict=True):
            at_ = np.lexsort((rng.random(len(p)), c))              # a random order of the coins inside each time
            q = p.iloc[at_].assign(side=p["side"].to_numpy())
            fake.append(q[q["side"] != 0])
        draws.append(pd.Series({k: v for k, v in cut(fake, own).items() if k != "_day"}))
    r = pd.DataFrame(draws)
    held = [p.assign(side=1.0) for p in rows]
    out = {"from": str(day.index.min().date()), "to": str(day.index.max().date()), "days": len(day),
           "trades a seed": sum(len(p) for p in real) // len(real), "own cost %": own * 100, **a, "day lo": lo, "day hi": hi,
           "day cut lo": clo, "day cut hi": chi, **{f"taker {k}": tk[k] for k in ("trade", "trade cut", "day", "day cut")},
           **{f"random {k}": r[k].mean() for k in ("trade", "trade cut", "coin cut", "day", "day cut", "day signed cut")},
           "beats random, day cut": (a["day cut"] > r["day cut"]).mean(), "beats random, trade cut":
           (a["trade cut"] > r["trade cut"]).mean()}
    if min(p["side"].min() for p in real) > 0:
        h = cut(held, own)
        out |= {f"always long {k}": h[k] for k in ("trade", "trade cut", "day", "day cut")}
    return name, out, day.rename(name)


def main() -> None:
    names = sys.argv[5:] or list(STAGES)
    with ProcessPoolExecutor(7) as ex:
        got = list(ex.map(stage, names))
    t = pd.DataFrame({n: o for n, o, _ in got})
    Path(OUT).mkdir(parents=True, exist_ok=True)
    t.T.to_csv(f"{OUT}/trim_history.csv")
    pd.concat([d for *_, d in got], axis=1).to_parquet(f"{OUT}/trim_history_days.parquet")
    for n, o, _ in got:
        print(f"\n== {n}")
        print("  " + "\n  ".join(f"{k:26s} {v:+.3f}" if isinstance(v, float) else f"{k:26s} {v}" for k, v in o.items()))


if __name__ == "__main__":
    main()
