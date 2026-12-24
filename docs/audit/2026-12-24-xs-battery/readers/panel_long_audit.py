"""Can the long book of the panel walk-forward be trusted (owner 2026-12-24, information and no rule)?
``python panel_long_audit.py ROOT RUNS OUT`` from the checkout's root. The book: buy where mu >= the fold's VAL 90th percentile,
8 h, 0.08 % a side. As an account: a slot of 1 / coins each, two 8 h sub-books, the fee on the turnover, cash earns 0."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "docs/audit/2026-12-06-mx-real-4h/readers", sys.argv[3]]
import trim_history as H  # noqa: E402

from nig_timenet_torch.eval import account as A  # noqa: E402

STEP, FEE, YEAR = pd.Timedelta("4h"), 0.0008, 365 ** 0.5


def funding(coins: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    """What a long pays in the 8 h after each time."""
    out = {}
    for c in coins:
        p = Path(H.ROOT) / "fund" / f"{c}.parquet"
        if p.exists():
            f = pd.read_parquet(p)
            t = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms").dt.round("h")
            s = f["last_funding_rate"].astype(float).groupby(t.dt.ceil("4h").to_numpy()).sum()     # settled in (t - 4 h, t]
            out[c] = s
    grid = pd.date_range(index[0], index[-1] + 3 * STEP, freq=STEP)
    f = pd.DataFrame(out).reindex(index=grid, columns=coins).fillna(0.0)
    return (f.shift(-1) + f.shift(-2)).reindex(index)


def run(w: pd.DataFrame, r: pd.DataFrame, fee: float = FEE) -> pd.Series:
    """Daily returns of the account."""
    eq = A.account_curve(w, r, fee, 2, STEP)
    return eq.groupby(eq.index.floor("D")).last().pct_change().fillna(0.0)


def line(d: pd.Series) -> dict:
    eq, x = (1 + d).cumprod(), d.to_numpy()
    i = np.random.default_rng(0).integers(0, len(x) - 9, (2000, len(x) // 10 + 1))
    b = x[(i[:, :, None] + np.arange(10)).reshape(2000, -1)[:, :len(x)]].mean(axis=1) * 100
    s = np.sort(x)
    c = round(len(x) * 0.05)
    return {"a year %": (eq.iloc[-1] ** (365 / len(d)) - 1) * 100, "sharpe": x.mean() / x.std() * YEAR,
            "max dd %": (1 - eq / eq.cummax()).max() * 100, "day %": x.mean() * 100, "lo": np.quantile(b, 0.05),
            "hi": np.quantile(b, 0.95), "cut both 5 %": s[c:-c].mean() * 100, "without best 10 days": s[:-10].sum() / len(x) * 100}


def book(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows with ``side``, rows with the one-day moves of VAL and TEST for the simple rules)."""
    c = ["time", "coin", "mu", "y_ret", "ret_1d"]
    kind, s = name.split()
    dirs = H.folds(f"{H.OLD}/panel-rolling-001/out", int(s)) if kind == "walk" else \
        [f"{H.OLD}/panel-001/train/relative_rank_loss_s{s}"]
    va, te = (H.tables(dirs, f"panel_frame_{k}", c) for k in ("val", "test"))
    out = []
    for k, (a, b) in enumerate(zip(va, te, strict=True)):
        assert a["time"].max() + 2 * STEP <= b["time"].min()
        am, bm = a.groupby("time")["ret_1d"].mean(), b.groupby("time")["ret_1d"].transform("mean")
        out.append(b.assign(fold=k, side=(b["mu"] >= np.quantile(a["mu"], 0.9)) * 1.0,
                            dip=(b["ret_1d"] <= np.nanquantile(a["ret_1d"], 0.1)) * 1.0,
                            rally=(b["ret_1d"] >= np.nanquantile(a["ret_1d"], 0.9)) * 1.0,
                            fall=(bm <= am.quantile(0.1)) * 1.0))
    return pd.concat(out, ignore_index=True)


def audit(name: str) -> dict:
    f = book(name)
    f["time"] = pd.to_datetime(f["time"])
    f["coin"] = f["coin"].astype(str)
    assert not f.duplicated(["time", "coin"]).any()
    px = H.price(sorted(set(f["coin"]) & set(H.COINS)))
    raw = {k: H.at(px.shift(-2 - k) / px.shift(-k) - 1, f["time"], f["coin"]) for k in (0, 1, 2, 6)}
    d = np.abs(raw[0] - f["y_ret"])
    out = {"rows": len(f), "coins": f["coin"].nunique(), "raw price known": np.isfinite(raw[0]).mean(),
           "label equals raw within 1e-5": (d[np.isfinite(d)] < 1e-5).mean(), "largest gap": np.nanmax(d)}
    r = f.pivot(index="time", columns="coin", values="y_ret").sort_index()
    there = r.notna()
    pick = f.pivot(index="time", columns="coin", values="side").reindex_like(r).eq(1)
    slots = r.shape[1]
    w, all_w = pick / slots, there / slots
    fund = funding(list(r.columns), r.index)
    late = {k: f.assign(v=v).pivot(index="time", columns="coin", values="v").reindex_like(r) for k, v in raw.items()}
    base = run(w, r - fund)
    basket, btc = r.mean(axis=1), r["BTCUSDT"]
    share = pick.sum(axis=1) / there.sum(axis=1)
    series = {"no funding": run(w, r), "MODEL with funding": base, "fee 0.05 %": run(w, r - fund, 0.0005),
              "fee 0.10 %": run(w, r - fund, 0.001), "fee 0.15 %": run(w, r - fund, 0.0015),
              "raw prices": run(w, late[0].fillna(0) - fund), "4 h late": run(w, late[1].fillna(0) - fund),
              "8 h late": run(w, late[2].fillna(0) - fund), "24 h late": run(w, late[6].fillna(0) - fund),
              "always long": run(all_w, r - fund), "always long at the same average size": run(all_w * share.mean(), r - fund)}
    for k in ("dip", "rally", "fall"):
        p = f.pivot(index="time", columns="coin", values=k).reindex_like(r).eq(1)
        series[f"simple rule: {k}"] = run(p / slots, r - fund)
    one = pd.DataFrame({"BTC": btc})
    fb = fund[["BTCUSDT"]].set_axis(["BTC"], axis=1)
    series["BTC held"] = run(one.notna() * 1.0, one - fb)
    series["BTC at the model's hours"] = run(share.to_frame("BTC"), one - fb)
    out["mean exposure"], out["accounts"] = share.mean(), {k: line(v) for k, v in series.items()}
    rng, n = np.random.default_rng(0), len(r)
    rank = [A.placebo_weights(pick, there, rng) / slots for _ in range(40)]
    coin = np.array([run(x, r - fund).mean() for x in rank]) * 100
    move = []
    for k in rng.integers(180, n - 180, 100):                        # the book's own hours, moved in time by 30 days or more
        e = pd.DataFrame({"b": np.roll(share.to_numpy(), k)}, r.index)
        move.append(run(e, (r - fund).mean(axis=1).to_frame("b")).mean() * 100)
    true = run(share.to_frame("b"), (r - fund).mean(axis=1).to_frame("b"))
    out["random coins"] = {"mean": coin.mean(), "highest": coin.max(), "model beats": (base.mean() * 100 > coin).mean()}
    out["moved hours"] = {"mean": np.mean(move), "95 %": np.quantile(move, 0.95), "own hours": true.mean() * 100,
                          "own beats": (true.mean() * 100 > np.array(move)).mean()}
    x = np.column_stack([np.ones(len(base)), series["always long"], series["BTC held"]])
    b, *_ = np.linalg.lstsq(x, base.to_numpy(), rcond=None)
    e = base.to_numpy() - x @ b
    se = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * e.var(ddof=3))
    out["regression"] = {"alpha % a day": b[0] * 100, "t": b[0] / se[0], "beta basket": b[1], "beta BTC": b[2]}
    fold = f.groupby(f["time"].dt.floor("D"))["fold"].first().reindex(base.index).ffill()
    out["by fold %"] = {int(k): ((1 + v).prod() - 1) * 100 for k, v in base.groupby(fold)}
    out["by year %"] = {int(k): ((1 + v).prod() - 1) * 100 for k, v in base.groupby(base.index.year)}
    t = f[f["side"] == 1].assign(net=lambda q: (q["y_ret"] - 2 * FEE) * 100)
    t["n"] = t.groupby("time")["net"].transform("size")
    out["trades"] = {"n": len(t), "mean %": t["net"].mean(), "hit %": (t["net"] > 0).mean() * 100,
                     "times with a trade": t["time"].nunique() / n,
                     "mean of the times %": t.groupby("time")["net"].mean().mean(),
                     **{f"trades at times with {a}-{z} coins": (len(q), q["net"].mean()) for a, z in ((1, 5), (6, 30), (31, 200))
                        for q in [t[t["n"].between(a, z)]]}}
    hours = t.groupby("time")["net"].sum().sort_values(ascending=False)
    out["trades"]["share of the summed profit in the best 1 % of the hours"] = hours.iloc[:max(1, len(hours) // 100)].sum() / hours.sum()
    top = t.groupby(t["time"].dt.floor("D"))["net"].sum().nlargest(8)
    out["best days (sum of trades %)"] = {str(k.date()): v for k, v in top.items()}
    base.to_frame("model").assign(basket=series["always long"], btc=series["BTC held"],
                                  dip=series["simple rule: dip"]).to_parquet(f"{H.OUT}/panel_long_{name.replace(' ', '_')}.parquet")
    return out


def main() -> None:
    Path(H.OUT).mkdir(parents=True, exist_ok=True)
    names = ["walk 0", "walk 1", "new days 0".replace("new days", "flat"), "flat 1"]
    with ProcessPoolExecutor(4) as ex:
        got = dict(zip(names, ex.map(audit, names), strict=True))
    Path(f"{H.OUT}/panel_long_audit.json").write_text(json.dumps(got, indent=1, default=float))
    for n, o in got.items():
        print(f"\n===== {n}")
        print(pd.DataFrame(o.pop("accounts")).T.to_string(float_format=lambda v: f"{v:+.3f}"))
        for k, v in o.items():
            print(" ", k, {a: (round(float(b), 4) if np.isscalar(b) else [round(float(z), 3) for z in b]) for a, b in v.items()}
                  if isinstance(v, dict) else round(float(v), 6))


if __name__ == "__main__":
    main()
