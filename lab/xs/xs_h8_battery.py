"""Battery v2 for a model that decides every 8 hours (xs_h8.py), at more than one fee.
Rules: docs/audit/2026-12-24-h8-battery/PREREGISTERED.md. No training, saved scores only.
``python lab/xs/xs_h8_battery.py ROOT RUNS OUT [--seeds 2] [--fill FILL.parquet] [--master MASTER_RUNS]`` writes
battery.json, daily.parquet and report.txt. RUNS holds ``early`` and ``judged``."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_battery as T  # noqa: E402
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402

FEES = {"0": 0.0, "0.16 %": 0.0008}  # of one whole trade; the number is a side
WAYS = {"8 h": {"hold": 1}, "band": {"hold": 1, "stay": 0.3}}
NEAR = {
    "8 h": {
        "5 % a side": {"share": 0.05},
        "20 % a side": {"share": 0.2},
        "held 16 h": {"hold": 2},
        "held 24 h": {"hold": 3},
    },
    "band": {
        "5 % a side": {"share": 0.05},
        "20 % a side": {"share": 0.2},
        "stay 20 %": {"stay": 0.2},
        "stay 40 %": {"stay": 0.4},
    },
}
SPREAD, LONGEST = 0.0002, 60
G: dict = {}


def parts(w: pd.DataFrame, m: dict, px: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily ``made`` (gross and funding) and ``turn``: the net at any fee a side is made - fee x turn."""
    p = H.daily(B.pnl(w, m, 1.0, px)).loc[T.BOTH]
    return pd.DataFrame({"gross": p["gross"], "fund": p["fund"], "made": p["gross"] + p["fund"], "turn": -p["cost"]})


def net(p: pd.DataFrame, fee: float) -> pd.Series:
    return p["made"] - fee * p["turn"]


def book(job: tuple) -> pd.DataFrame:
    """signal (or the seed and the span of a random one), options -> the daily parts of that book."""
    sig, o = job
    m, uni, o = G["m"], G["uni"], dict(o)
    if isinstance(sig, tuple):
        z = np.random.default_rng(1000 + sig[0]).normal(size=uni.shape).astype(np.float32)
        sig = pd.DataFrame(z, uni.index, uni.columns).ewm(span=sig[1]).mean()
    coins = o.pop("coins", None)
    known, inside = (G["risk"], uni) if coins is None else (None, uni & coins)
    return parts(B.weights(sig, m, inside, window=H.WINDOW, known=known, **o), m)


def rules(m: dict) -> dict[str, pd.DataFrame]:
    """Simple rules known at the decision; the funding paid at the decision itself is in row t - 1."""
    lc = np.log(m["c"])
    return {
        "REV8H": -lc.diff(),
        "REV24H": -lc.diff(3),
        "MOM30": lc.diff(90),
        "LOWVOL": -lc.diff().rolling(180, min_periods=120).std(),
        "CARRY": -m["fund"].shift(1).rolling(21).mean(),
    }


def positions(sig: pd.DataFrame, m: dict, uni: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Every 8 h position of the traded tenth with the same weight, over the basket, after funding and before the fee."""
    w = B.weights(sig, m, uni, hold=1, window=H.WINDOW, known=G["risk"]).loc[T.BOTH]
    y = H.label(m, uni)
    r = np.sign(w) * (y.sub(y.mean(axis=1), axis=0) - m["fund"]).loc[T.BOTH]
    out = {}
    for f, c in FEES.items():
        for name, k in (("all", w != 0), ("long", w > 0), ("short", w < 0)):
            v = np.sort((r.where(k) - 2 * c).to_numpy().ravel())
            v = v[np.isfinite(v)] * 100
            n = round(len(v) * 0.05)
            out[f"{name}, fee {f}"] = {
                "n": len(v),
                "hit %": (v > 0).mean() * 100,
                "mean %": v.mean(),
                "median %": np.median(v),
                "win %": v[v > 0].mean(),
                "loss %": v[v <= 0].mean(),
                "profit factor": v[v > 0].sum() / -v[v <= 0].sum(),
                "both 5 % cut": v[n:-n].mean(),
            }
    return out, w


def order(sig: pd.DataFrame, m: dict, uni: pd.DataFrame) -> dict:
    s, px = sig.where(uni), m["px"]
    y = H.label(m, uni)
    lag = {k: B.rank_ic(s, y.shift(-k)).loc[T.BOTH] for k in range(-3, 7)}
    d = y.loc[T.BOTH].where(s.loc[T.BOTH].notna())
    q, ex = np.ceil(s.loc[T.BOTH].rank(axis=1, pct=True) * 10), d.sub(d.mean(axis=1), axis=0)
    now = lag[0]
    ahead = {8 * h: B.rank_ic(s, (px.shift(-h) / px - 1).where(uni)).loc[T.BOTH].mean() for h in (1, 2, 3, 6, 15, 30)}
    return {
        "ic_by_8h_step": {8 * k: v.mean() for k, v in lag.items()},
        "ic_whole_horizon": ahead,
        "ic_ci": B.block_ci(now.dropna().to_numpy(), block=15),
        "rows_above_0": float((now > 0).mean()),
        "ic_by_hour": now.groupby(now.index.hour).mean().to_dict(),
        "ic_by_year": now.groupby(now.index.year).mean().to_dict(),
        "deciles": {k: ex.where(q == k).mean(axis=1).mean() * 100 for k in range(1, 11)},
    }


def judge(name: str, fee: float, g: dict, w: pd.DataFrame) -> dict:
    """The figures and the checks of one book at one fee. ``g``: every daily book that was run for it."""
    n, m = net(g["own"], fee), G["m"]
    d = {
        "spans": {k: E.line(n.loc[s]) for k, s in T.SPANS.items()},
        "quarters": {str(k): v * 100 for k, v in n.groupby(n.index.to_period("Q")).sum().items()},
    }
    s, year = n.sort_values(), n.rolling(365).sum().dropna()
    c = round(len(s) * 0.05)
    d["days"] = {
        "above 0": (n > 0).mean(),
        "without best 10": s[:-10].mean() * 100,
        "without best 5 %": s[:-c].mean() * 100,
        "both 5 % cut": s[c:-c].mean() * 100,
        "rolling years above 0": (year > 0).mean(),
        "worst year": year.min() * 100,
    }
    coin = (
        (w * (m["px"].shift(-1) / m["px"] - 1).fillna(0.0) - w * m["fund"]).sum() - w.diff().abs().sum() * fee
    ) * 100
    d["coins"] = {
        "sum": coin.sum(),
        "without best 10": coin.sort_values()[:-10].sum(),
        "above 0": (coin[coin != 0] > 0).mean(),
    }
    d |= {
        k: {a: net(v, fee).mean() * 100 for a, v in g[k].items()}
        for k in ("near", "late", "turnover", "volatility", "age")
    }
    d["more"] = net(g["own"], fee + SPREAD).mean() * 100
    refs = (
        pd.DataFrame({k: net(v, fee) for k, v in g["refs"].items()} | {"basket": G["basket"]})
        .reindex(n.index)
        .fillna(0.0)
    )
    d["references"], d["left_over"] = {k: E.line(v) for k, v in refs.items()}, T.left_over(n, refs)
    rnd = [net(v, fee) for v in g["random"]]
    d["random"] = {
        "mean": np.mean([x.mean() for x in rnd]) * 100,
        "95 %": np.quantile([x.mean() for x in rnd], 0.95) * 100,
        "above": np.mean([n.mean() > x.mean() for x in rnd]),
    }
    d["deflated_sharpe"] = T.deflated_sharpe(
        n.to_numpy(), float(np.std([x.mean() / x.std() for x in rnd], ddof=1)), T.TRIALS
    )
    f = d["spans"]["four years"]
    d["checks"] = {
        k: bool(v)
        for k, v in {
            "1 CI90 above 0": f["lo"] > 0,
            "2 both spans above 0": min(d["spans"][k]["net"] for k in ("2022-24", "2024-26")) > 0,
            "3 at least 11 of 16 quarters": f["q"] >= 11,
            "4 pays with 0.02 % a side more": d["more"] > 0,
            "5 four hours late keeps half": d["late"]["4 h late"] >= 0.5 * f["net"] and d["late"]["4 h late"] > 0,
            "6 without its 10 best days": d["days"]["without best 10"] > 0,
            "7 without its 10 best coins": d["coins"]["without best 10"] > 0,
            "8 every turnover third": min(d["turnover"].values()) > 0,
            "9 above 99 % of random": d["random"]["above"] >= 0.99,
            "10 left after the references": d["left_over"]["lo"] > 0,
            "11 neighbour settings": min(d["near"].values()) > 0,
            "13 deflated Sharpe 0.95": d["deflated_sharpe"] >= 0.95,
            "14 fall at most 15 %": f["maxdd"] <= 15,
            "15 rolling years 90 % above 0": d["days"]["rolling years above 0"] >= 0.9,
        }.items()
    }
    d["passed"], d["verdict"] = sum(d["checks"].values()), T.judge(d["checks"])
    return d


def report(r: dict) -> str:
    def t(rows: dict) -> str:
        return pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}")

    a, out = r["books"], ["BATTERY v2 on 8 h rows, % of capital a day unless said. " + r["about"]]
    for s in T.SPANS:
        out.append(
            f"\n[MONEY] {s}\n" + t({k: v["spans"][s] for k, v in a.items()} | {k: v[s] for k, v in r["master"].items()})
        )
    out.append("\n[PARTS]\n" + t(r["parts"]))
    for k in ("late", "near", "turnover", "volatility", "age", "days", "coins", "random"):
        rows = {n: v[k] for n, v in a.items()}
        out.append(
            f"\n[{k.upper()}]\n"
            + (
                t(rows)
                if k != "near"
                else "\n".join(f"{n}: { {x: round(y, 3) for x, y in v.items()} }" for n, v in rows.items())
            )
        )
    out.append(
        "\n[LUCK AND REFERENCES]\n"
        + t(
            {
                n: {
                    "deflated Sharpe": v["deflated_sharpe"],
                    **{f"left {k}": v["left_over"][k] for k in ("alpha", "lo", "hi", "r2")},
                    **{k: x["net"] for k, x in v["references"].items()},
                }
                for n, v in a.items()
            }
        )
    )
    out.append("\n[POSITIONS of 8 h, over the basket]\n" + t(r["positions"]))
    out.append(
        "\n[ORDER]\n"
        + "\n".join(
            f"{k}: { {x: round(float(y), 4) for x, y in v.items()} if isinstance(v, dict) else np.round(v, 4) }"
            for k, v in r["order"].items()
        )
    )
    out.append(
        "\n[QUARTERS]\n"
        + pd.DataFrame({n: v["quarters"] for n, v in a.items()}).to_string(float_format=lambda v: f"{v:.1f}")
    )
    out.append(
        "\n[CORRELATION of the daily net]\n"
        + pd.DataFrame(r["correlation"]).to_string(float_format=lambda v: f"{v:.2f}")
    )
    out.append(
        "\n[CHECKS] (12, every seed above 0, cannot be tested with one seed)\n"
        + pd.DataFrame(
            {n: {k: "pass" if x else "FAIL" for k, x in v["checks"].items()} for n, v in a.items()}
        ).to_string()
    )
    out.append(
        "\n[VERDICT]\n" + "\n".join(f"{n}: {v['passed']} of {len(v['checks'])}, {v['verdict']}" for n, v in a.items())
    )
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="master")
    ap.add_argument("--seeds", default="2")
    ap.add_argument("--fill", type=Path)
    ap.add_argument("--master", type=Path)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m4 = H.bars(a.root)
    (m, uni), (late, _) = H.grid(m4, a.root), H.grid(m4, a.root, late=True)
    del m4
    one = E.seeds(a.runs, uni, a.name, tuple(int(s) for s in a.seeds.split(",")))
    keep = slice("2022-01-01", None)  # the tests start in 2022-07, the risk needs 60 days
    m, late, uni = ({k: v.loc[keep] for k, v in m.items()}, {k: v.loc[keep] for k, v in late.items()}, uni.loc[keep])
    sig, lc = E.mean_rank(one).loc[keep], np.log(m["c"])
    basket = H.daily(H.label(m, uni).mean(axis=1).to_frame("b"))["b"].loc[T.BOTH]
    G.update(m=m, uni=uni, risk=B.risk(m, uni, H.WINDOW), basket=basket)
    groups = {
        "turnover": T.thirds(m["qv"].rolling(90, min_periods=75).median(), uni),
        "volatility": T.thirds(lc.diff().rolling(180, min_periods=120).std(), uni),
        "age": T.thirds(m["c"].notna().cumsum().astype(float), uni),
    }
    w = {k: B.weights(sig, m, uni, window=H.WINDOW, known=G["risk"], **o) for k, o in WAYS.items()}
    own, fork = {k: parts(v, m) for k, v in w.items()}, get_context("fork")
    prices = {}
    if a.fill:
        f = pd.read_parquet(a.fill)
        for k in ("first 15 min", "first hour", "1 h late"):  # a coin month that was not found keeps the kind price
            q = f.pivot(index="time", columns="coin", values=k).reindex(index=uni.index, columns=uni.columns)
            prices[k] = m["px"] * q.fillna(1.0)
    with ProcessPoolExecutor(a.procs, mp_context=fork) as ex:
        spans = (1, 1.5, 2, 3, 5, 8, 12, 20, 40)
        jobs = {("span", k, s): ((0, s), o) for k, o in WAYS.items() for s in spans}
        jobs |= {("near", k, n): (sig, o | x) for k, o in WAYS.items() for n, x in NEAR[k].items()}
        jobs |= {
            (g, k, n): (sig, o | {"coins": v}) for k, o in WAYS.items() for g, t in groups.items() for n, v in t.items()
        }
        jobs |= {("refs", k, n): (s, o) for k, o in WAYS.items() for n, s in rules(m).items()}
        got = dict(zip(jobs, ex.map(book, jobs.values()), strict=True))
        span = {
            k: min(spans, key=lambda s: abs(got["span", k, s]["turn"].mean() - own[k]["turn"].mean())) for k in WAYS
        }
        print(
            "random spans",
            span,
            {k: (round(got["span", k, span[k]]["turn"].mean(), 2), round(own[k]["turn"].mean(), 2)) for k in WAYS},
            flush=True,
        )
        jobs = {(k, i): ((i, span[k]), o) for k, o in WAYS.items() for i in range(a.draws)}
        rnd = dict(zip(jobs, ex.map(book, jobs.values(), chunksize=4), strict=True))
    res = {
        "about": f"{uni.loc[T.BOTH].sum(axis=1).mean():.0f} coins a moment, {own['8 h'].index[0].date()} .. {own['8 h'].index[-1].date()}, "
        f"seeds {a.seeds}",
        "books": {},
        "master": {},
    }
    days = {"basket": basket}
    for k in WAYS:
        g = {
            "own": own[k],
            "random": [rnd[k, i] for i in range(a.draws)],
            "late": {
                "at the decision": own[k],
                **{n: parts(w[k], m, p) for n, p in prices.items()},
                "4 h late": parts(w[k], late),
            },
        }
        g |= {x: {n: v for (y, z, n), v in got.items() if (y, z) == (x, k)} for x in ("near", "refs", *groups)}
        for f, c in FEES.items():
            res["books"][f"{k}, fee {f}"], days[f"{k}, fee {f}"] = judge(k, c, g, w[k].loc[T.BOTH]), net(own[k], c)
    res["parts"] = {
        k: {
            **(v[["gross", "fund"]].mean() * 100).to_dict(),
            "turnover": v["turn"].mean(),
            "break-even a side %": v["made"].mean() / v["turn"].mean() * 100,
            "break-even a trade %": v["made"].mean() / v["turn"].mean() * 200,
            "beta": np.polyfit(basket.reindex(v.index), v["made"], 1)[0],
        }
        for k, v in own.items()
    }
    if a.master:
        d = X.load(a.root)
        u = X.universe(d)
        v = B.weights(E.mean_rank(E.seeds(a.master, u)), d, u)
        for f, c in FEES.items():
            x = B.pnl(v, d, c)["net"].loc[T.BOTH]
            res["master"][f"daily MASTER, fee {f}"], days[f"daily MASTER, fee {f}"] = (
                {s: E.line(x.loc[z]) for s, z in T.SPANS.items()},
                x,
            )
    res["positions"], _ = positions(sig, m, uni)
    res["order"] = order(sig, m, uni)
    days = pd.DataFrame(days).dropna()
    res["correlation"] = days.corr().to_dict()
    days.to_parquet(a.out / "daily.parquet")
    (a.out / "battery.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (a.out / "report.txt").write_text(report(res), encoding="utf-8")
    print(report(res))


if __name__ == "__main__":
    main()
