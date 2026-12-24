"""Battery v2: the many-angle judgment of a daily cross-section model, on the days of its book and not on single trades.
Rules: docs/audit/2026-12-24-xs-battery/PREREGISTERED.md. No training, saved scores only.
``python lab/xs/xs_battery.py ROOT RUNS OUT [--procs 8] [--draws 200]`` writes battery.json, daily.parquet, report.txt.
A new model is one line in ``ARMS``: folder under RUNS (it holds ``early`` and ``judged``), seed-folder name, seeds."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

ARMS = {
    "MASTER": ("masterens-001", "master", (2, 3, 4, 5)),
    "OURS6": ("longtrain-001", "direct158mse", (0, 1, 2, 3, 4, 5)),
    "NOCOINS": ("nocoins-001/nocoins", "master", (2, 3, 4, 5)),
    "OWNMSE": ("ownmse-001", "direct158mse", (0, 1, 2)),
}
HALVES = ("MASTER", "OURS6")
SPANS = {"2022-24": slice(*R.EARLY), "2024-26": slice(*R.JUDGED), "four years": slice(R.EARLY[0], R.JUDGED[1])}
BOTH, TRIALS = SPANS["four years"], 60
COSTS, LATE = (0.0, 0.0005, 0.0008, 0.0012, 0.0015, 0.002, 0.0025, 0.003, 0.004), (0, 1, 2, 3, 5)
SHARES, HOLDS, AHEAD = (0.05, 0.10, 0.20, 0.30), (1, 3, 5, 10, 20), (1, 2, 3, 5, 10, 20)
G: dict = {}  # the market, inherited by the forked workers


# ---------------------------------------------------------------- pure pieces (tested in tests/lab/test_xs_battery.py)
def fall(net: pd.Series) -> pd.Series:
    eq = (1 + net).cumprod()
    return eq / eq.cummax().clip(lower=1.0) - 1


def deflated_sharpe(net: np.ndarray, trial_sd: float, trials: int) -> float:
    """Bailey and Lopez de Prado (2014): the chance that the true daily Sharpe is above the best one ``trials`` useless
    signals would show, whose daily Sharpe ratios spread by ``trial_sd``."""
    sr, n = net.mean() / net.std(ddof=1), len(net)
    g = np.euler_gamma
    best = trial_sd * ((1 - g) * norm.ppf(1 - 1 / trials) + g * norm.ppf(1 - 1 / (trials * np.e)))
    var = 1 - skew(net) * sr + (kurtosis(net, fisher=False) - 1) / 4 * sr**2
    return float(norm.cdf((sr - best) * np.sqrt(n - 1) / np.sqrt(var)))


def left_over(net: pd.Series, others: pd.DataFrame, block: int = 5, draws: int = 1000) -> dict:
    """Regression of the daily net on other books: what is left a day, with a block bootstrap of the whole fit."""
    z = np.column_stack([np.ones(len(net)), others.to_numpy()])
    y, n, rng = net.to_numpy(), len(net), np.random.default_rng(0)
    coef = np.linalg.lstsq(z, y, rcond=None)[0]
    idx = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[
        :, :n
    ]
    boot = [np.linalg.lstsq(z[i], y[i], rcond=None)[0][0] for i in idx]
    lo, hi = np.quantile(boot, [0.05, 0.95])
    r2 = 1 - (y - z @ coef).var() / y.var()
    return {
        "alpha": coef[0] * 100,
        "lo": lo * 100,
        "hi": hi * 100,
        "r2": r2,
        "loadings": dict(zip(others.columns, coef[1:].tolist(), strict=True)),
    }


def paired(a: pd.Series, b: pd.Series, block: int = 5, draws: int = 4000) -> list[float]:
    """Mean daily difference a less b in % of capital, with its CI95."""
    d, rng = (a - b).to_numpy(), np.random.default_rng(0)
    n = len(d)
    idx = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)
    lo, hi = np.quantile(d[idx[:, :n]].mean(axis=1), [0.025, 0.975])
    return [d.mean() * 100, lo * 100, hi * 100]


def judge(c: dict[str, bool]) -> str:
    ok = sum(c.values())
    return "SOLID" if ok == len(c) else "PROMISING" if ok >= len(c) - 3 else "WEAK"


# ---------------------------------------------------------------- the work that is spread over the cores
def book(job: tuple) -> pd.DataFrame | pd.Series:
    """kind, signal (or seed), options -> the daily net of that book, four years."""
    kind, sig, o = job
    m, uni = G["m"], G["uni"]
    if kind == "random":
        z = pd.DataFrame(np.random.default_rng(1000 + sig).normal(size=uni.shape), uni.index, uni.columns)
        sig = z.ewm(span=o["span"]).mean()
    inside = uni if o.get("coins") is None else uni & o["coins"]
    w = B.weights(sig, m, inside, o.get("share", B.SHARE), o.get("hold", B.HOLD))
    p = B.pnl(w, m).loc[BOTH]
    return p if kind == "parts" else p["net"]


def run(ex, jobs: dict) -> dict:
    return dict(zip(jobs, ex.map(book, jobs.values()), strict=True))


def turnover(p: pd.DataFrame) -> float:
    return float(-p["cost"].mean() / B.COST)


def thirds(x: pd.DataFrame, uni: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r = x.where(uni).rank(axis=1, pct=True)
    return {"low": r <= 1 / 3, "middle": (r > 1 / 3) & (r <= 2 / 3), "high": r > 2 / 3}


# ---------------------------------------------------------------- one model
def order(sig: pd.DataFrame) -> dict:
    """Does it order the coins? The rank IC by horizon (from the traded price) and the return by decile."""
    m, uni, px = G["m"], G["uni"], G["m"]["px"]
    s, by = sig.where(uni), {}
    for h in AHEAD:
        ic = B.rank_ic(s, (px.shift(-h) / px - 1).where(uni)).loc[BOTH].dropna()
        lo, hi = B.block_ci(ic.to_numpy(), block=max(5, h))
        by[h] = [ic.mean(), lo, hi]
        if h == B.HOLD:
            share = float((ic > 0).mean())
    y = X.label(m, uni).loc[BOTH]
    s = s.loc[BOTH].where(y.notna())
    q = np.ceil(s.rank(axis=1, pct=True) * 10)
    ex = y.sub(y.where(s.notna()).mean(axis=1), axis=0)
    dec = {
        k: [ex.where(q == k).mean(axis=1).mean() * 100, ex.where(q == k).median(axis=1).mean() * 100]
        for k in range(1, 11)
    }
    return {"ic": by, "ic_days_above_0": share, "deciles": dec}


def trades(sig: pd.DataFrame) -> dict:
    """Every five-day position of the traded tenth with the same weight, over the basket, after 0.16 % and funding."""
    m, uni = G["m"], G["uni"]
    w = B.weights(sig, m, uni, hold=1).loc[BOTH]
    y = X.label(m, uni)
    y = y.sub(y.mean(axis=1), axis=0).loc[BOTH]
    fund = m["fund"][::-1].rolling(B.HOLD, min_periods=1).sum()[::-1].loc[BOTH]
    side = np.sign(w.to_numpy())
    r = side * (y - fund).to_numpy() - 2 * B.COST
    out = {}
    for name, k in (("all", side != 0), ("long", side > 0), ("short", side < 0)):
        v = r[k & np.isfinite(r)]
        out[name] = {
            "n": len(v),
            "hit": (v > 0).mean(),
            "mean": v.mean() * 100,
            "median": np.median(v) * 100,
            "win": v[v > 0].mean() * 100,
            "loss": v[v <= 0].mean() * 100,
            "profit_factor": v[v > 0].sum() / -v[v <= 0].sum(),
            "worst_1%": np.quantile(v, 0.01) * 100,
            "best_1%": np.quantile(v, 0.99) * 100,
        }
    return out


def states(net: pd.Series) -> dict:
    """The net in states of the market that were known at the decision, and (last two) on the day itself."""
    m, uni = G["m"], G["uni"]
    r = m["c"].pct_change(fill_method=None).where(uni)
    basket, spread = r.mean(axis=1), r.std(axis=1).rolling(5).mean()
    trend, vol = basket.rolling(30).sum(), basket.rolling(20).std()
    out = {"market rose 30 days": trend > 0, "market fell 30 days": trend <= 0}
    for name, v in (("volatility", vol), ("dispersion", spread)):
        k = v.loc[BOTH].rank(pct=True)
        out |= {f"{name} low": k <= 1 / 3, f"{name} middle": (k > 1 / 3) & (k <= 2 / 3), f"{name} high": k > 2 / 3}
    day = G["basket"]
    out |= {"day itself up": day > 0, "day itself down": day <= 0}
    res = {}
    for k, v in out.items():
        x = net[v.reindex(net.index).fillna(False).astype(bool)]
        res[k] = [len(x), x.mean() * 100, x.std() / len(x) ** 0.5 * 100]
    return res


def model(
    ex, name: str, w: pd.DataFrame, sig: pd.DataFrame, seeds: dict[str, pd.DataFrame]
) -> tuple[dict, pd.DataFrame]:
    m, uni, ret = G["m"], G["uni"], G["ret"]
    p = B.pnl(w, m).loc[BOTH]
    n = p["net"]
    d = {
        "spans": {k: E.line(n.loc[s]) for k, s in SPANS.items()},
        "parts": (p.mean() * 100).to_dict(),
        "turnover": turnover(p),
        "gross_exposure": w.loc[BOTH].abs().sum(axis=1).mean(),
        "beta": np.polyfit(G["basket"].reindex(n.index), n, 1)[0],
        "scored": float((sig.notna() & uni).loc[BOTH].sum().sum() / uni.loc[BOTH].sum().sum()),
        "days": len(n),
    }
    q = n.groupby(n.index.to_period("Q")).sum() * 100
    d["quarters"] = {str(k): v for k, v in q.items()}
    d["months"] = {str(k): v for k, v in (n.groupby(n.index.to_period("M")).sum() * 100).items()}
    d["order"], d["trades"], d["states"] = order(sig), trades(sig), states(n)
    d["cost"] = {c * 100: B.pnl(w, m, c)["net"].loc[BOTH].mean() * 100 for c in COSTS}
    d["break_even"] = float((p["gross"] + p["fund"]).mean() / d["turnover"] * 100)
    d["late"] = {k: B.pnl(w.shift(k).fillna(0.0), m)["net"].loc[BOTH].mean() * 100 for k in LATE}
    d["reversed"] = B.pnl(-w, m)["net"].loc[BOTH].mean() * 100
    s, year = n.sort_values(), n.rolling(365).sum().dropna()
    d["days_view"] = {
        "without_best": {k: s.iloc[:-k].mean() * 100 for k in (5, 10, 20, 40)},
        "above_0": float((n > 0).mean()),
        "worst": {str(k.date()): v * 100 for k, v in s.iloc[:5].items()},
        "cvar_5%": s.iloc[: len(s) // 20].mean() * 100,
        "years_above_0": float((year > 0).mean()),
        "worst_year": year.min() * 100,
        "skew": float(skew(n)),
        "months_above_0": float(np.mean([v > 0 for v in d["months"].values()])),
    }
    under = fall(n) < 0
    d["days_view"]["longest_under_water"] = int(under.groupby((~under).cumsum()).sum().max())
    coin = ((w * ret - w * m["fund"]).loc[BOTH].sum() * 100).sort_values()
    d["coins"] = {
        "best": coin.iloc[::-1][:10].to_dict(),
        "worst": coin.iloc[:10].to_dict(),
        "sum": coin.sum(),
        "without_best_10": coin.iloc[:-10].sum() + p["cost"].sum() * 100,
        "traded": int((w.loc[BOTH] != 0).any().sum()),
        "above_0": float((coin[coin != 0] > 0).mean()),
    }
    long, short = w.clip(lower=0), w.clip(upper=0)
    legs = pd.DataFrame(
        {
            k: (v * ret - v * m["fund"]).sum(axis=1).loc[BOTH]
            - (v * G["basket_all"].to_numpy()[:, None]).sum(axis=1).loc[BOTH]
            for k, v in (("long", long), ("short", short))
        }
    )
    d["legs"] = {
        k: {"mean": v.mean() * 100, "by_year": {str(y): x * 100 for y, x in v.groupby(v.index.year).sum().items()}}
        for k, v in legs.items()
    }
    if name != "HALF":  # HALF is two books: these need one signal
        jobs = {("grid", a, h): ("net", sig, {"share": a, "hold": h}) for a in SHARES for h in HOLDS}
        jobs |= {(g, k, 0): ("net", sig, {"coins": v}) for g, t in G["thirds"].items() for k, v in t.items()}
    else:
        jobs = {}
        parts = [G["signals"][k] for k in HALVES]
        for i, one in enumerate(parts):
            jobs |= {("grid", a, h, i): ("net", one, {"share": a, "hold": h}) for a in SHARES for h in HOLDS}
            jobs |= {(g, k, 0, i): ("net", one, {"coins": v}) for g, t in G["thirds"].items() for k, v in t.items()}
    jobs |= {("seed", k, 0): ("net", v, {}) for k, v in seeds.items()}
    got: dict = {}
    for k, v in run(ex, jobs).items():
        got.setdefault(k[:3], []).append(v)
    got = {k: sum(v) / len(v) for k, v in got.items()}
    d["grid"] = {f"{a:.2f}|{h}": got["grid", a, h].mean() * 100 for a in SHARES for h in HOLDS}
    d["groups"] = {g: {k: got[g, k, 0].mean() * 100 for k in t} for g, t in G["thirds"].items()}
    d["seeds"] = {
        k: E.line(got["seed", k, 0])
        | {
            "early": got["seed", k, 0].loc[SPANS["2022-24"]].mean() * 100,
            "judged": got["seed", k, 0].loc[SPANS["2024-26"]].mean() * 100,
        }
        for k in seeds
    }
    rank = [v.loc[BOTH] for v in seeds.values()]
    d["seed_agreement"] = float(
        np.mean([a.corrwith(b, axis=1).mean() for i, a in enumerate(rank) for b in rank[i + 1 :]])
    )
    d["left_over"] = left_over(n, G["refs"].loc[n.index])
    rnd = G["random"]
    d["above_random"], d["over_random"] = (
        float((n.mean() * 100 > rnd["net"]).mean()),
        n.mean() * 100 - float(np.mean(rnd["net"])),
    )
    d["deflated_sharpe"] = deflated_sharpe(n.to_numpy(), float(np.std(rnd["sr_day"], ddof=1)), TRIALS)
    f = d["spans"]["four years"]
    d["checks"] = {
        "1 CI90 above 0": f["lo"] > 0,
        "2 both spans above 0": min(d["spans"][k]["net"] for k in ("2022-24", "2024-26")) > 0,
        "3 at least 11 of 16 quarters": f["q"] >= 11,
        "4 pays at 0.15 % a side": d["cost"][0.15] > 0,
        "5 one day late keeps half": d["late"][1] >= 0.5 * f["net"],
        "6 without its 10 best days": d["days_view"]["without_best"][10] > 0,
        "7 without its 10 best coins": d["coins"]["without_best_10"] > 0,
        "8 every turnover third": min(d["groups"]["turnover"].values()) > 0,
        "9 above 99 % of random": d["above_random"] >= 0.99,
        "10 left after the references": d["left_over"]["lo"] > 0,
        "11 neighbour settings": min(d["grid"][k] for k in ("0.05|5", "0.20|5", "0.10|3", "0.10|10")) > 0,
        "12 every seed above 0": min(v["net"] for v in d["seeds"].values()) > 0,
        "13 deflated Sharpe 0.95": d["deflated_sharpe"] >= 0.95,
        "14 fall at most 15 %": f["maxdd"] <= 15,
        "15 rolling years 90 % above 0": d["days_view"]["years_above_0"] >= 0.9,
    }
    d["checks"] = {k: bool(v) for k, v in d["checks"].items()}
    d["passed"], d["verdict"] = sum(d["checks"].values()), judge(d["checks"])
    return d, pd.DataFrame({name: n, f"{name}|long": legs["long"], f"{name}|short": legs["short"]})


def report(res: dict) -> str:
    def t(rows: dict) -> str:
        return pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}")

    a = res["models"]
    out = ["BATTERY v2, % of capital a day unless said. " + res["about"]]
    for s in SPANS:
        out.append(
            f"\n[MONEY] {s}\n"
            + t({k: v["spans"][s] for k, v in a.items()} | {k: v[s] for k, v in res["references"].items()})
        )
    pick = {
        "PARTS": lambda v: (
            v["parts"]
            | {"turnover": v["turnover"], "exposure": v["gross_exposure"], "beta": v["beta"], "scored": v["scored"]}
        ),
        "ORDER rank IC by days ahead": lambda v: (
            {k: x[0] for k, x in v["order"]["ic"].items()} | {"days IC > 0": v["order"]["ic_days_above_0"]}
        ),
        "ORDER mean 5-day return over the basket by decile": lambda v: {
            k: x[0] for k, x in v["order"]["deciles"].items()
        },
        "LEGS over the basket before cost": lambda v: {k: x["mean"] for k, x in v["legs"].items()},
        "TRADES traded tenth, %": lambda v: v["trades"]["all"],
        "TRADES long": lambda v: v["trades"]["long"],
        "TRADES short": lambda v: v["trades"]["short"],
        "COST net by cost a side %": lambda v: v["cost"] | {"break-even": v["break_even"]},
        "DELAY net by days late": lambda v: v["late"],
        "DAYS": lambda v: (
            {f"without best {k}": x for k, x in v["days_view"]["without_best"].items()}
            | {k: x for k, x in v["days_view"].items() if not isinstance(x, dict)}
        ),
        "STATES of the market": lambda v: {k: x[1] for k, x in v["states"].items()},
        "COINS": lambda v: {k: x for k, x in v["coins"].items() if not isinstance(x, dict)},
        "GRID share a side | days held": lambda v: v["grid"],
        "SEEDS net": lambda v: {k: x["net"] for k, x in v["seeds"].items()} | {"agreement": v["seed_agreement"]},
        "LUCK": lambda v: {
            "above_random": v["above_random"],
            "over_random": v["over_random"],
            "deflated_sharpe": v["deflated_sharpe"],
            "reversed": v["reversed"],
        },
        "LEFT after REV5, MOM30, LOWVOL, CARRY, basket": lambda v: {
            k: v["left_over"][k] for k in ("alpha", "lo", "hi", "r2")
        },
    }
    out += [f"\n[{k}]\n" + t({n: f(v) for n, v in a.items()}) for k, f in pick.items()]
    out += [
        f"\n[GROUPS {g}]\n" + t({n: v["groups"][g] for n, v in a.items()}) for g in next(iter(a.values()))["groups"]
    ]
    out.append(
        "\n[COINS best and worst]\n"
        + "\n".join(
            f"{n}: best { ({k: round(x, 1) for k, x in v['coins']['best'].items()}) }\n   worst "
            f"{ ({k: round(x, 1) for k, x in v['coins']['worst'].items()}) }"
            for n, v in a.items()
        )
    )
    out.append(
        "\n[PAIRED difference, CI95]\n"
        + "\n".join(f"{k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in res["paired"].items())
    )
    out.append(
        "\n[CORRELATION of the daily net]\n"
        + pd.DataFrame(res["correlation"]).to_string(float_format=lambda v: f"{v:.2f}")
    )
    out.append(
        "\n[CHECKS]\n"
        + pd.DataFrame(
            {n: {k: "pass" if x else "FAIL" for k, x in v["checks"].items()} for n, v in a.items()}
        ).to_string()
    )
    out.append(
        "\n[VERDICT]\n"
        + "\n".join(f"{n}: {v['passed']} of {len(v['checks'])}, {v['verdict']}" for n, v in a.items())
        + f"\nbest: {res['best']}"
    )
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = X.load(a.root)
    uni = X.universe(m)
    ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
    basket = ret.where(uni).mean(axis=1)
    lc = np.log(m["c"])
    G.update(
        m=m,
        uni=uni,
        ret=ret,
        basket=basket.loc[BOTH],
        basket_all=basket.fillna(0.0),
        thirds={
            "turnover": thirds(m["qv"].rolling(30, min_periods=25).median(), uni),
            "volatility": thirds(lc.diff().rolling(60, min_periods=40).std(), uni),
            "age": thirds(m["c"].notna().cumsum().astype(float), uni),
        },
    )
    one = {k: E.seeds(a.runs / f, uni, n, ids) for k, (f, n, ids) in ARMS.items()}
    sig = {k: E.mean_rank(v) for k, v in one.items()}
    G["signals"] = sig
    refs = {k: B.pnl(B.weights(s, m, uni), m)["net"].loc[BOTH] for k, s in R.rules(m).items()}
    G["refs"] = pd.DataFrame(refs | {"basket": G["basket"]}).fillna(0.0)
    w = {k: B.weights(s, m, uni) for k, s in sig.items()}
    w["HALF"] = sum(w[k] for k in HALVES) / 2
    sig["HALF"] = sum(sig[k] for k in HALVES) / 2
    aim = turnover(B.pnl(w["MASTER"], m).loc[BOTH])
    fork = get_context("fork")
    with ProcessPoolExecutor(a.procs, mp_context=fork) as ex:
        spans = (3, 5, 8, 12, 20, 30, 45, 60)
        rough = [
            pd.DataFrame(np.random.default_rng(0).normal(size=uni.shape), uni.index, uni.columns).ewm(span=s).mean()
            for s in spans
        ]
        t = {
            s: turnover(p) for s, p in run(ex, {s: ("parts", z, {}) for s, z in zip(spans, rough, strict=True)}).items()
        }
        span = min(t, key=lambda s: abs(t[s] - aim))
        rnd = list(run(ex, {i: ("random", i, {"span": span}) for i in range(a.draws)}).values())
    G["random"] = {
        "span": span,
        "turnover": t[span],
        "net": [x.mean() * 100 for x in rnd],
        "sr_day": [x.mean() / x.std() for x in rnd],
    }
    path = pd.concat(rnd, axis=1).cumsum()
    print(
        "market ready",
        uni.shape,
        "random span",
        span,
        "turnover",
        round(t[span], 3),
        "MASTER",
        round(aim, 3),
        flush=True,
    )
    models, daily = {}, []
    with ProcessPoolExecutor(a.procs, mp_context=fork) as ex:  # forked again: the workers now see the random books
        for k in w:
            own = {
                f"{a_}{i}": s
                for a_ in (HALVES if k == "HALF" else (k,))
                for i, s in zip(ARMS[a_][2], one[a_], strict=True)
            }
            models[k], d = model(ex, k, w[k], sig[k], own)
            daily.append(d)
            print(k, models[k]["passed"], models[k]["verdict"], flush=True)
    daily = pd.concat(
        [
            *daily,
            pd.DataFrame(refs),
            pd.DataFrame(
                {
                    "basket": G["basket"],
                    "random|05": path.quantile(0.05, axis=1),
                    "random|50": path.median(axis=1),
                    "random|95": path.quantile(0.95, axis=1),
                }
            ),
        ],
        axis=1,
    ).dropna()
    names = list(w)
    res = {
        "about": f"{uni.shape[1]} coins, {uni.loc[BOTH].sum(axis=1).mean():.0f} a day, "
        f"{daily.index[0].date()} .. {daily.index[-1].date()}",
        "models": models,
        "references": {k: {s: E.line(v.loc[x]) for s, x in SPANS.items()} for k, v in refs.items()},
        "random": G["random"],
        "paired": {f"{x} less {y}": paired(daily[x], daily[y]) for i, y in enumerate(names) for x in names[i + 1 :]},
        "correlation": daily[names + list(refs)].corr().to_dict(),
        "best": max(names, key=lambda k: (models[k]["passed"], models[k]["spans"]["four years"]["sr_year"])),
    }
    daily.to_parquet(a.out / "daily.parquet")
    (a.out / "battery.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (a.out / "report.txt").write_text(report(res), encoding="utf-8")
    print(report(res))


if __name__ == "__main__":
    main()
