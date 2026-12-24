"""PANELMIX (PREREGISTERED_PANELMIX.md): 80 % MASTER + 20 % of the panel's long book. ``python panel_mix.py ROOT RUNS OUT`` from
the checkout's root; MASTER's days come from RUNS/xs-battery-001/daily.parquet."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import panel_long_audit as P
import panel_long_hour as U

H, YEAR, HALF = P.H, 365 ** 0.5, pd.Timestamp("2024-07-01")


def sharpe(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=-1) / x.std(axis=-1) * YEAR


def drawdown(x: np.ndarray) -> float:
    e = np.concatenate([[1.0], (1 + x).cumprod()])
    return float((1 - e / np.maximum.accumulate(e)).max() * 100)


def hourly(coins: list[str]) -> pd.DataFrame:
    jobs = [(c, str(p)) for c in coins for p in pd.period_range("2023-01", "2026-06", freq="M")]
    with ThreadPoolExecutor(48) as ex:
        got = [x for x in ex.map(U.month, jobs) if x is not None]
    by = {}
    for x in got:
        by.setdefault(x.name, []).append(x)
    px = pd.concat({c: pd.concat(v) for c, v in by.items()}, axis=1).sort_index()
    return px.resample("1h").last()


def parts() -> tuple[pd.DataFrame, list[pd.Series]]:
    f = [P.book(f"walk {s}") for s in (0, 1)]
    px, got, moved = hourly(sorted(f[0]["coin"].astype(str).unique())), [], []
    for b in f:
        b["time"], b["coin"] = pd.to_datetime(b["time"]), b["coin"].astype(str)

        def wide(v: str, b: pd.DataFrame = b) -> pd.DataFrame:
            return b.pivot(index="time", columns="coin", values=v).sort_index()

        b["late"] = H.at(px.shift(-9) / px.shift(-1) - 1, b["time"], b["coin"])
        r, pick, n = wide("y_ret"), wide("side").eq(1), b["coin"].nunique()
        fund = P.funding(list(r.columns), r.index)
        share, basket = pick.sum(axis=1) / r.notna().sum(axis=1), (r - fund).mean(axis=1).to_frame("b")
        rng, m = np.random.default_rng(0), len(r)
        got.append(pd.DataFrame({
            "PANEL": P.run(pick / n, r - fund), "late": P.run(pick / n, wide("late").fillna(0.0) - fund),
            "dip": P.run(wide("dip").eq(1) / n, r - fund), "hours": P.run(share.to_frame("b"), basket)}))
        moved.append([P.run(pd.DataFrame({"b": np.roll(share.to_numpy(), k)}, r.index), basket)
                      for k in rng.integers(180, m - 180, 100)])
    return (got[0] + got[1]) / 2, [(a + b) / 2 for a, b in zip(*moved, strict=True)]


def main() -> None:
    d, moved = parts()
    days = pd.read_parquet(f"{H.RUNS}/xs-battery-001/daily.parquet")
    d = d.join(days[["MASTER", "HALF"]], how="inner").iloc[1:]
    m, first = d["MASTER"].to_numpy(), np.asarray(d.index < HALF)

    def mix(x: np.ndarray, share: float = 0.2) -> np.ndarray:
        return (1 - share) * m + share * x

    rows = {"MASTER": m, "PANEL": d["PANEL"].to_numpy(), "HALF": d["HALF"].to_numpy()}
    rows |= {f"{100 - s} % MASTER + {s} % PANEL": mix(rows["PANEL"], s / 100) for s in (10, 20, 30, 50)}
    rows |= {f"80/20 with {k}": mix(d[k].to_numpy()) for k in ("late", "dip", "hours")}
    out, vol, last = {}, m.std(), np.asarray(d.index >= "2025-06-15")
    for k, x in rows.items():
        s = np.sort(x)
        c = round(len(x) * 0.05)
        out[k] = {"net a day %": x.mean() * 100, "sharpe": sharpe(x), "2023-24H1": sharpe(x[first]), "2024H2-26": sharpe(x[~first]),
                  "last year": sharpe(x[last]), "volatility %": x.std() * 100, "max dd %": drawdown(x),
                  "max dd % at MASTER's volatility": drawdown(x * vol / x.std()), "both 5 % cut": s[c:-c].mean() * 100}
    t = pd.DataFrame(out).T
    print(f"{len(d)} days, {d.index[0].date()} .. {d.index[-1].date()}\n" + t.to_string(float_format=lambda v: f"{v:.3f}"))
    p, worst = d["PANEL"], d["MASTER"] <= d["MASTER"].quantile(0.05)
    print("\ncorrelation", round(p.corr(d["MASTER"]), 3), "| one day before, after",
          [round(p.shift(k).corr(d["MASTER"]), 3) for k in (1, -1)], "| dip", round(d["dip"].corr(d["MASTER"]), 3))
    print("PANEL on MASTER's worst 5 % of days, %", round(p[worst].mean() * 100, 3), "on the others", round(p[~worst].mean() * 100, 3))
    rng, n = np.random.default_rng(0), len(d)
    i = (rng.integers(0, n - 9, (5000, n // 10 + 1))[:, :, None] + np.arange(10)).reshape(5000, -1)[:, :n]
    a = {k: rows[k] for k in ("80 % MASTER + 20 % PANEL", "70 % MASTER + 30 % PANEL", "80/20 with late", "80/20 with dip", "HALF")}
    ci = {k: np.quantile(sharpe(x[i]) - sharpe(m[i]), [0.05, 0.5, 0.95]) for k, x in a.items()}
    for k, v in ci.items():
        print(f"Sharpe less MASTER's, {k}: {sharpe(a[k]) - sharpe(m):+.3f} [{v[0]:+.3f}, {v[2]:+.3f}]")
    fake = np.array([sharpe(mix(x.reindex(d.index).to_numpy())) for x in moved])
    own, k = sharpe(rows["80/20 with hours"]), "80 % MASTER + 20 % PANEL"
    print("moved hours: Sharpe mean", round(fake.mean(), 3), "95 %", round(np.quantile(fake, 0.95), 3), "own", round(own, 3))
    q = "max dd % at MASTER's volatility"
    rules = [bool((t.loc[k, ["2023-24H1", "2024H2-26"]] > t.loc["MASTER", ["2023-24H1", "2024H2-26"]]).all()), bool(ci[k][0] > 0),
             bool(t.loc[k, q] < t.loc["MASTER", q]), bool(t.loc["80/20 with late", "sharpe"] > t.loc["MASTER", "sharpe"]),
             bool(own > np.quantile(fake, 0.95)), bool(t.loc[k, "sharpe"] > t.loc["80/20 with dip", "sharpe"])]
    print("\nrules 1-6", rules, "->", "PASS" if all(rules) else "PROMISING" if rules[0] and rules[2] and rules[4] else "NO")
    d.to_csv(f"{Path(H.OUT)}/panel_mix_days.csv", float_format="%.7g")


if __name__ == "__main__":
    main()
