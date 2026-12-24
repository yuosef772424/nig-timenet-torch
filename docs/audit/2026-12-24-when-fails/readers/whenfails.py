"""Round WHENFAILS (../PREREGISTERED.md): when do the trained models win and lose, and could it be known before?
``python whenfails.py ROOT SCORES.npz [CACHE]`` from the repository root. Unsealed coins, days before 2026-07-01, saved scores only.
SCORES.npz: one array per ``span|name_sK|quarter`` (days of the quarter x coins), float32."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_run as R  # noqa: E402

SPANS = {"2022-24": slice(*R.EARLY), "2024-26": slice(*R.JUDGED), "four years": slice(R.EARLY[0], R.JUDGED[1])}
SHOCK, FEE, H, DROP = 0.20, 2 * B.COST, B.HOLD, 0.20
MODELS = {"MASTER": ("master", (2, 3, 4, 5)), "OWNMSE": ("direct158mse", (0, 1, 2)),
          "DIRECT158": ("direct158", (0, 1, 2)), "DIRECTW": ("D2", (0, 1, 2))}


# ---------------------------------------------------------------- signals
def load_scores(path: str, uni: pd.DataFrame) -> tuple[dict, dict]:
    """The mean of the seeds' daily ranks, and the spread of those ranks between the seeds."""
    z, sig, spread = np.load(path), {}, {}
    q = uni.index.to_period("Q")
    for k, (name, ids) in MODELS.items():
        ranks = []
        for s in ids:
            a = np.full(uni.shape, np.nan)
            for key in (f for f in z.files if f.split("|")[1] == f"{name}_s{s}"):
                a[q == pd.Period(key.split("|")[2], "Q")] = z[key]
            ranks.append(pd.DataFrame(a, uni.index, uni.columns).where(uni).rank(axis=1, pct=True))
        sig[k] = sum(ranks) / len(ranks)
        spread[k] = pd.DataFrame(np.std([r.to_numpy() for r in ranks], axis=0), uni.index, uni.columns)
    return sig, spread


def conditions(m: dict, uni: pd.DataFrame) -> tuple[dict, dict]:
    """What is known at the decision: per coin and per day. Funding is shifted as in the CARRY rule."""
    lc = np.log(m["c"])
    r = m["c"].pct_change(fill_method=None)
    basket = r.where(uni).mean(axis=1)
    over = r.sub(basket, axis=0)
    fund = m["fund"].shift(2).rolling(7).mean()
    coin = {"age": m["c"].notna().cumsum().astype(float), "turnover": m["qv"].rolling(30, min_periods=25).median(),
            "vol60": lc.diff().rolling(60, min_periods=40).std(), "ret5": lc.diff(5), "ret30": lc.diff(30),
            "funding": fund, "vol_spike": m["qv"] / m["qv"].rolling(30, min_periods=25).median(),
            "maxmove30": over.abs().rolling(30, min_periods=25).max()}
    day = {"basket30": basket.rolling(30).sum(), "basketvol20": basket.rolling(20).std(),
           "dispersion": lc.diff(5).where(uni).std(axis=1),
           "shocks7": (over.abs() > SHOCK).where(uni).mean(axis=1).rolling(7).mean(),
           "funding_mean": fund.where(uni).mean(axis=1)}
    return {k: v.where(uni) for k, v in coin.items()}, day


# ---------------------------------------------------------------- trades
class Market:
    def __init__(self, m: dict, uni: pd.DataFrame):
        self.m, self.uni = m, uni
        ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
        self.basket = ret.where(uni).mean(axis=1).fillna(0.0)
        self.ret = ret
        over = ret.sub(self.basket, axis=0)
        self.over = over
        fwd = lambda d: sum(d.shift(-i).fillna(0.0) for i in range(H)).to_numpy()  # noqa: E731
        self.f_over, self.f_fund = fwd(over), fwd(m["fund"])
        self.f_fair = fwd(over.clip(-SHOCK, SHOCK))
        self.f_lossclip = {1: fwd(over.clip(lower=-SHOCK)), -1: fwd(over.clip(upper=SHOCK))}
        hold = [over.shift(-i).to_numpy() for i in range(H)]
        self.up, self.down = np.nanmax(hold, axis=0) > SHOCK, np.nanmin(hold, axis=0) < -SHOCK
        self.f_basket = fwd(self.basket.to_frame())[:, 0]


def trades(raw: pd.DataFrame, k: Market) -> pd.DataFrame:
    """One row per (decision day, coin): weight, and returns per unit of notional, signed by the side."""
    w = raw.to_numpy()
    d, j = np.nonzero(w)
    s = np.sign(w[d, j]).astype(int)
    t = pd.DataFrame({"d": d, "j": j, "side": s, "w": np.abs(w[d, j]) / H, "gross": s * k.f_over[d, j],
                      "fair": s * k.f_fair[d, j], "fund": -s * k.f_fund[d, j],
                      "shock": np.where(s > 0, k.down[d, j], k.up[d, j])})
    t["onesided"] = np.where(s > 0, k.f_lossclip[1][d, j], -k.f_lossclip[-1][d, j])
    for c in ("gross", "fair", "onesided"):
        t[f"net_{c}"] = t[c] + t["fund"] - FEE
    t["date"] = raw.index[d]
    return t


def day_sum(t: pd.DataFrame, col: str, span: slice, index: pd.DatetimeIndex) -> pd.Series:
    return (t["w"] * t[col]).groupby(t["date"]).sum().reindex(index[index.slice_indexer(span.start, span.stop)]).fillna(0)


def boot(x: np.ndarray, block: int = 10, draws: int = 1000) -> np.ndarray:
    """Row indices of block resamples of the days."""
    rng, n = np.random.default_rng(0), len(x)
    i = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)
    return i[:, :n]


def ci95(x: np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(x[boot(x, 5, 4000)].mean(axis=1), [0.025, 0.975]))


# ---------------------------------------------------------------- part 1
def part1(name: str, t: pd.DataFrame, index) -> dict:
    a = t.set_index("date").loc[SPANS["four years"]]
    p, w = a["net_gross"].to_numpy(), a["w"].to_numpy()
    win, loss, cut = p > 0, p <= 0, max(1, int(0.01 * len(p)))
    o, c = np.argsort(p), w * p
    row = {"trades": len(p), "hit%": 100 * win.mean(), "median bp": 1e4 * np.median(p), "mean bp": 1e4 * np.average(p, weights=w),
           "median win%": 100 * np.median(p[win]), "median loss%": 100 * np.median(p[loss]),
           "worst1% trade%": 100 * p[o[:cut]].mean(), "wins erased by one": -p[o[:cut]].mean() / np.median(p[win]),
           "worst1% of loss%": 100 * c[o[:cut]].sum() / c[loss].sum(), "best1% of gain%": 100 * c[o[-cut:]].sum() / c[win].sum()}
    for y, v in (("money", "net_gross"), ("FAIR", "net_fair"), ("ONESIDED", "net_onesided")):
        for s in ("2022-24", "2024-26"):
            row[f"{y} {s}"] = 100 * day_sum(t, v, SPANS[s], index).mean()
    return row


# ---------------------------------------------------------------- part 2
def shock_risk(args) -> np.ndarray:
    """Walk-forward probability of a shock for every coin and day, refitted each quarter on days before it."""
    x, y, u, index, sides = args
    out = np.full((len(sides), *u.shape), np.nan)
    par = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.8,
               lambda_l2=10, verbosity=-1, num_threads=2, seed=0)
    for q in pd.period_range("2022-07-01", index[-1], freq="Q"):
        tr = (index < q.start_time - pd.Timedelta(days=H + 2))[:, None] & u
        te = ((index >= q.start_time) & (index <= q.end_time))[:, None] & u
        for i in range(len(sides)):
            out[i][te] = lgb.train(par, lgb.Dataset(x[tr], y[i][tr].astype(float)), 150).predict(x[te])
    return out


def auc_day(score: np.ndarray, y: np.ndarray, u: np.ndarray, days: np.ndarray) -> float:
    """Mean over the days (weighted by the events) of the AUC between the coins of that day."""
    num = den = 0.0
    for d in days:
        g = u[d] & np.isfinite(score[d])
        a, b = y[d, g], score[d, g]
        n1 = a.sum()
        if 0 < n1 < len(a):
            r = pd.Series(b).rank().to_numpy()
            num += n1 * (r[a].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(a) - n1))
            den += n1
    return num / den


def leg_flags(t: pd.DataFrame, value: np.ndarray, share: float) -> np.ndarray:
    """True for the ``share`` of each day's leg with the highest value."""
    r = pd.Series(value, t.index).groupby([t["d"], t["side"]]).rank(pct=True, method="first")
    return (r > 1 - share).to_numpy()


def drop_and_scale(raw: pd.DataFrame, t: pd.DataFrame, out: np.ndarray) -> pd.DataFrame:
    """The day's leg without the flagged coins, scaled back to the leg's gross."""
    v = t["w"].where(~out, 0.0)
    g = [t["d"], t["side"]]
    v = v * t["w"].groupby(g).transform("sum") / v.groupby(g).transform("sum") * t["side"] * H
    w = np.zeros(raw.shape)
    w[t["d"], t["j"]] = v
    return pd.DataFrame(w, raw.index, raw.columns)


def book_net(raw: pd.DataFrame, m: dict) -> pd.Series:
    return B.pnl(raw.rolling(H, min_periods=1).mean(), m)["net"] * 100


def squeeze(raw: pd.DataFrame, t: pd.DataFrame, risk: dict, m: dict) -> dict:
    v = np.where(t["side"] > 0, risk["down"][t["d"], t["j"]], risk["up"][t["d"], t["j"]])
    v = np.nan_to_num(v, nan=-1)
    top = leg_flags(t, v, DROP)
    base, kept = book_net(raw, m), book_net(drop_and_scale(raw, t, top), m)
    rng = np.random.default_rng(1)
    rand = sum(book_net(drop_and_scale(raw, t, leg_flags(t, rng.random(len(t)), DROP)), m) for _ in range(20)) / 20
    r = {}
    for n, s in SPANS.items():
        d = (kept - rand).loc[s].dropna().to_numpy()
        r |= {f"base {n}": base.loc[s].mean(), f"kept {n}": kept.loc[s].mean(), f"rand {n}": rand.loc[s].mean(),
              f"diff {n}": d.mean()}
    r["diff lo"], r["diff hi"] = ci95((kept - rand).loc[SPANS["four years"]].dropna().to_numpy())
    a = t.assign(top=top).set_index("date").loc[SPANS["four years"]]
    for sd, nm in ((1, "long"), (-1, "short")):
        b = a[a["side"] == sd]
        c, sh = b["w"] * b["gross"], b["shock"]
        r[f"{nm}: % trades with a shock"] = 100 * sh.mean()
        r[f"{nm}: % of shock loss in top fifth"] = 100 * c[sh & b["top"]].sum() / c[sh].sum()
        r[f"{nm}: % of leg profit in top fifth"] = 100 * c[b["top"]].sum() / c.sum()
        r[f"{nm}: shock cost %/day"] = 100 * c[sh].sum() / 1461
        r[f"{nm}: all others %/day"] = 100 * c[~sh].sum() / 1461
    return r


# ---------------------------------------------------------------- part 3
def z_of(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """num, den: (days, 2) sums of P&L and notional for the top and the bottom group -> difference in bp and its z."""
    f = lambda a, b: a[..., 0] / b[..., 0] - a[..., 1] / b[..., 1]  # noqa: E731
    i = boot(num)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = f(num.sum(0), den.sum(0)) * 1e4
        s = np.nanstd(f(num[i].sum(1), den[i].sum(1))) * 1e4
    return float(d), float(d / s)


def contrast(t: pd.DataFrame, grp: np.ndarray, col: str, days: pd.DatetimeIndex) -> dict:
    """grp: 1 top, 0 bottom, -1 neither."""
    a = t.assign(g=grp, p=t["w"] * t[col])
    a = a[a["g"] >= 0]
    tab = lambda c: a.pivot_table(index="date", columns="g", values=c, aggfunc="sum").reindex(  # noqa: E731
        index=days, columns=[1, 0]).fillna(0.0)
    p, w, r = tab("p"), tab("w"), {}
    for n, s in SPANS.items():
        r[n], r[f"z {n}"] = z_of(p.loc[s].to_numpy(), w.loc[s].to_numpy())
        for g, nm in ((1, "top"), (0, "low")):
            r[f"{nm} {n}"] = 1e4 * p.loc[s, g].sum() / max(w.loc[s, g].sum(), 1e-12)
    return r


def when(t: pd.DataFrame, coin: dict, day: dict, index, col: str) -> pd.DataFrame:
    rows = {}
    for sd, nm in ((1, "long"), (-1, "short")):
        leg = t[t["side"] == sd]
        for k, v in coin.items():
            r = pd.Series(v.to_numpy()[leg["d"], leg["j"]], leg.index).groupby(leg["d"]).rank(pct=True, method="first")
            rows[f"{nm} | {k}"] = contrast(leg, np.select([r > 2 / 3, r <= 1 / 3], [1, 0], -1), col, index)
    for k, v in day.items():
        r = v.rolling(365, min_periods=120).rank(pct=True).to_numpy()[t["d"]]
        rows[f"book | {k}"] = contrast(t, np.select([r > 2 / 3, r <= 1 / 3], [1, 0], -1), col, index)
    return pd.DataFrame(rows).T


def verdicts(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """a: MASTER, b: OWNMSE."""
    sg = np.sign(a["four years"])
    both = (np.sign(a["2022-24"]) == sg) & (np.sign(a["2024-26"]) == sg)
    same = np.sign(b["four years"]) == sg
    real = both & same & (a["z four years"].abs() > 3.1) & (b["z four years"].abs() > 1.65)
    hint = both & same & (a["z four years"].abs() > 2)
    return pd.Series(np.select([real, hint], ["REAL", "HINT"], ""), a.index)


# ---------------------------------------------------------------- main
def one_model(args) -> tuple:
    name, sig, spread, k, coin, day, risk = args
    raw = B.weights(sig, k.m, k.uni, hold=1)
    t = trades(raw, k)
    out = {"p1": part1(name, t, raw.index)}
    if risk is not None:
        out["sq"] = squeeze(raw, t, risk, k.m)
        net = book_net(raw, k.m)
        c = {**coin, "disagreement": spread}
        d = {**day, "disagreement_mean": spread.where(k.uni).mean(axis=1), "own20": net.reindex(raw.index).shift(1).rolling(20).mean()}
        out["when"] = when(t, c, d, raw.index, "net_gross")
        out["when_fair"] = when(t, c, d, raw.index, "net_fair")
        out["check"] = net.loc[SPANS["four years"]].mean()
        fb = pd.Series(k.f_basket, raw.index).loc[SPANS["four years"]]
        gross = {s: (t["w"] * t["net_gross"] * 100).where(t["side"] == s).groupby(t["date"]).sum().reindex(fb.index) for s in (1, -1)}
        cut = pd.cut(fb * 100, [-np.inf, -10, -3, 3, 10, np.inf])
        out["after"] = pd.DataFrame({"days": cut.value_counts(sort=False), "long": gross[1].groupby(cut, observed=False).mean(),
                                     "short": gross[-1].groupby(cut, observed=False).mean()})
        out["trades"] = t
    return name, out


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    sig, spread = load_scores(sys.argv[2], uni)
    k = Market(m, uni)
    coin, day = conditions(m, uni)
    x = np.stack([v.to_numpy(np.float32) for v in coin.values()]
                 + [np.repeat(v.to_numpy(np.float32)[:, None], uni.shape[1], 1) for v in day.values()], axis=2)
    u = uni.to_numpy()
    rng = np.random.default_rng(0)
    rand = {f"RANDOM{i}": pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni) for i in range(20)}
    rules = {n: R.rules(m)[n].where(uni) for n in ("MOM30", "LOWVOL")}
    with ProcessPoolExecutor(4) as ex:
        up, dn = ex.map(shock_risk, [(x, [y], u, uni.index, [0]) for y in (k.up, k.down)])
        risk = {"up": up[0], "down": dn[0]}
        jobs = [(n, s, spread[n], k, coin, day, risk if n != "DIRECTW" else None) for n, s in sig.items()]
        jobs += [(n, s, None, k, coin, day, None) for n, s in {**rules, **rand}.items()]
        res = dict(ex.map(one_model, jobs))
    if len(sys.argv) > 3:
        pd.to_pickle({"res": res, "risk": risk}, sys.argv[3])
    report(res, risk, k, coin, u, uni.index)


def report(res, risk, k, coin, u, index) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 40)
    f3 = {"float_format": lambda v: f"{v:.3f}"}
    f1 = {"float_format": lambda v: f"{v:.1f}"}
    print("CHECK net, four years:", {n: round(o["check"], 3) for n, o in res.items() if "check" in o}, "(recorded 0.053, 0.031, 0.020)")
    p1 = pd.DataFrame({n: o["p1"] for n, o in res.items()}).T
    r = p1[p1.index.str.startswith("RANDOM")]
    p1 = pd.concat([p1.drop(r.index), pd.DataFrame({"RANDOM mean": r.mean(), "RANDOM max": r.max()}).T])
    print("\nPART 1\n" + p1.iloc[:, :10].to_string(**f1) + "\n\nyardsticks, net % a day\n" + p1.iloc[:, 10:].to_string(**f3))
    days = np.flatnonzero((index >= R.EARLY[0]) & (index <= R.JUDGED[1]))
    v = coin["vol60"].to_numpy()
    print("\nPART 2 AUC inside the day, model against volatility alone")
    for n, y in (("up", k.up), ("down", k.down)):
        print(f"  {n}: base rate {100 * y[days][u[days]].mean():.2f} %  AUC {auc_day(risk[n], y, u, days):.3f}  volatility {auc_day(v, y, u, days):.3f}")
    sq = pd.DataFrame({n: o["sq"] for n, o in res.items() if "sq" in o})
    print(sq.to_string(**f3))
    ok = {n: (s["diff lo"] > 0 and s["diff 2022-24"] > 0 and s["diff 2024-26"] > 0, s["diff four years"] <= 0) for n, s in sq.items()}
    a, b = ok["MASTER"], ok["OWNMSE"]
    print("SQUEEZE:", "WORKS" if a[0] and b[0] else "FAILS" if a[1] or b[1] else "UNDECIDED")
    cols = ["low four years", "top four years", "four years", "z four years", "2022-24", "2024-26"]
    for w in ("when", "when_fair"):
        t = res["MASTER"][w][cols].copy()
        for o in ("OWNMSE", "DIRECT158"):
            t[f"{o} diff"], t[f"{o} z"] = res[o][w]["four years"], res[o][w]["z four years"]
        t["verdict"] = verdicts(res["MASTER"][w], res["OWNMSE"][w])
        print(f"\nPART 3 {w}: MASTER, bp a trade, top less bottom third" + (" (information only)" if w != "when" else ""))
        print(t.to_string(**f1))
    for n in ("MASTER", "OWNMSE"):
        print(f"\nAfterwards only, {n}: net % a day by the basket's 5-day move\n" + res[n]["after"].to_string(**f3))


if __name__ == "__main__":
    main()
