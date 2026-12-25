"""Round BADDAYS (../PREREGISTERED.md): ``python bad_read.py CACHE.pkl MASTER_DIR MANY_DIR`` (``QUARTER_sSEED.npy``, or arch_train's
folders) from the repository root. Results are % of a trade, the mean over the trades entered on a day."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_short as Z  # noqa: E402

SHARES, H, DROP = (100, 20, 10, 5), 5, 0.20
HALVES = {"2022-24": slice("2022-07-01", "2024-06-30"), "2024-26": slice("2024-07-01", "2026-06-08")}


def scores(folder: str, uni: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """The mean of the seeds' daily ranks, the mean raw score of the day, and the quarters by seed."""
    by, q = {}, uni.index.to_period("Q")
    for f in Path(folder).rglob("*.npy"):
        a, s = (f.stem.split("_s") if "_s" in f.stem else (f.stem, f.parent.name.split("_s")[1]))
        by.setdefault(s, {})[a] = np.load(f)
    ranks, raw = [], []
    for got in by.values():
        z = np.full(uni.shape, np.nan)
        for a, v in got.items():
            z[q == pd.Period(a)] = v
        z = pd.DataFrame(z, uni.index, uni.columns).where(uni)
        ranks.append(z.rank(axis=1, pct=True))
        raw.append(z.mean(axis=1))
    n = sum(r.notna().astype(int) for r in ranks)
    return sum(r.fillna(0) for r in ranks) / n.where(n > 0), pd.concat(raw, axis=1).mean(axis=1), {s: len(v) for s, v in by.items()}


def picks(sig: pd.DataFrame, ok: pd.DataFrame, risk: pd.DataFrame, share: int) -> tuple[np.ndarray, np.ndarray]:
    """The desk's one-sided choice: the strongest and the weakest ``share`` %, the sells without their riskiest fifth."""
    s, n = sig.where(ok), (sig.notna() & ok).sum(axis=1)
    k = np.maximum(1, np.round(n * share / 100)).to_numpy()[:, None]
    buy = s.rank(axis=1, ascending=False, method="first").to_numpy() <= k
    sell = s.rank(axis=1, method="first").to_numpy() <= k
    if share:
        r = risk.where(sell).rank(axis=1, pct=True, method="first").to_numpy()
        sell = sell & ~((r > 1 - DROP) & (sell.sum(1, keepdims=True) >= 5))
    return buy, sell


def runs(x: pd.Series) -> pd.DataFrame:
    """Every run of lost days: first day, length, sum of the days' results."""
    lost = x < 0
    g = (lost != lost.shift()).cumsum()[lost]
    return pd.DataFrame({"first": x.index.to_series()[lost].groupby(g).first(), "last": x.index.to_series()[lost].groupby(g).last(),
                         "days": x[lost].groupby(g).size(), "sum": x[lost].groupby(g).sum()}).reset_index(drop=True)


def in_runs(x: pd.Series, least: int = 5) -> tuple[float, int]:
    r = runs(x)
    return 100 * r.loc[r["days"] >= least, "days"].sum() / max(1, r["days"].sum()), int(r["days"].max())


def shuffled(x: pd.Series, draws: int = 200) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    return tuple(np.mean([in_runs(pd.Series(rng.permutation(x.to_numpy()), x.index)) for _ in range(draws)], axis=0))


def boot_corr(a: np.ndarray, b: np.ndarray, level: float, block: int = 10, draws: int = 4000) -> tuple[float, float, float]:
    a, b = (pd.Series(v).rank().to_numpy() for v in (a, b))
    rng, n = np.random.default_rng(0), len(a)
    i = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    x, y = a[i] - a[i].mean(1, keepdims=True), b[i] - b[i].mean(1, keepdims=True)
    r = (x * y).sum(1) / np.sqrt((x**2).sum(1) * (y**2).sum(1))
    return float(np.corrcoef(a, b)[0, 1]), *np.quantile(r, [(1 - level) / 2, (1 + level) / 2])


def known(c: dict, raw: pd.Series, base: dict, own: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """What is known at 00:00 UTC. The results of trades count from their close on: six days later."""
    m, uni = c["m"], c["uni"]
    r = m["c"].pct_change(fill_method=None)
    b, lc = r.where(uni).mean(axis=1), np.log(m["c"])
    mean = m["c"].rolling(50, min_periods=40).mean()
    out = {"market, last 1 day": b, "market, last 5 days": b.rolling(5).sum(), "market, last 20 days": b.rolling(20).sum(),
           "market, last 60 days": b.rolling(60).sum(), "BTC, last 5 days": lc["BTCUSDT"].diff(5), "BTC, last 30 days": lc["BTCUSDT"].diff(30),
           "share of coins above their 50-day mean": (m["c"] > mean).where(uni).mean(axis=1), "market's volatility, 20 days": b.rolling(20).std(),
           "dispersion of the coins, 5 days": lc.diff(5).where(uni).std(axis=1), "jumps of the last 7 days": c["day"]["shocks7"],
           "mean funding, 7 days": c["day"]["funding_mean"], "turnover against its 30 days": (m["qv"].where(uni).sum(axis=1).pipe(lambda v: v / v.rolling(30).mean())),
           "mean raw score of the day": raw, "result of all buys closed in the last 5 days": base["buy"].reindex(uni.index).shift(6).rolling(5, min_periods=3).mean(),
           "the choice's own result closed in the last 10 days": own.reindex(uni.index).shift(6).rolling(10, min_periods=5).mean()}
    return pd.DataFrame(out).reindex(days)


def main() -> None:
    c = pd.read_pickle(sys.argv[1])
    uni, days = c["uni"], c["buy"].index
    gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
    risk, moved = c["risk"].loc[days], (c["m"]["px"].shift(-H) / c["m"]["px"] - 1).where(uni).mean(axis=1).loc[days] * 100
    ok = gain["buy"].notna() & gain["sell"].notna()
    res, sigs, table = {}, {}, {}
    for name, folder in zip(("MASTER", "MANY"), sys.argv[2:4]):
        sig, raw, have = scores(folder, uni)
        sig = sig.loc[days]
        sigs[name] = sig, raw
        full = sig.notna().any(axis=1)
        print(f"{name}: quarters by seed {have}, days {int(full.sum())}, coins a day {ok[full].sum(axis=1).mean():.0f}")
        for share in SHARES:
            for side, on in zip(("buy", "sell"), picks(sig, ok, risk, share), strict=True):
                res[name, side, share] = gain[side].where(on).mean(axis=1)[full]
    names = list(sigs)
    base = {s: res["MASTER", s, 100] for s in gain}                # all coins: no model (the sells without the riskiest fifth)
    print(f"\n0. ALL COINS, NO MODEL: buys {base['buy'].mean():+.2f} % a trade, days lost {100 * (base['buy'] < 0).mean():.0f} %; sells "
          f"{base['sell'].mean():+.2f}, lost {100 * (base['sell'] < 0).mean():.0f} %; both lost {100 * ((base['buy'] < 0) & (base['sell'] < 0)).mean():.0f} %; "
          f"correlation of the two {base['buy'].corr(base['sell']):+.2f}")
    print("\n1. MARKET OR MODEL. result = all coins on that side + what the choice added")
    for (n, s, k), x in res.items():
        b = base[s].reindex(x.index)
        a, lost = x - b, x < 0
        table[n, s, k] = {"net": x.mean(), "days lost %": 100 * lost.mean(), "added": a.mean(), "variance from market %": 100 * x.cov(b) / x.var(),
                          "lost days: result": x[lost].mean(), "market": b[lost].mean(), "choice": a[lost].mean(), "choice > 0 on lost days %": 100 * (a[lost] > 0).mean(),
                          "days in runs of 5+ %": in_runs(x)[0], "longest": in_runs(x)[1]}
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(pd.DataFrame(table).T.round(2).to_string())

    print("\n2. RUNS OF LOST DAYS: share of the lost days inside runs of five or more, longest run")
    for n in names:
        for s in gain:
            x = res[n, s, 10]
            five = [in_runs(x.iloc[i::H], 2) for i in range(H)]
            alone = [np.mean([in_runs(pd.Series(np.random.default_rng(j).permutation(x.iloc[i::H].to_numpy())), 2)[0] for j in range(100)]) for i in range(H)]
            print(f"  {n} {s} 10 %: real {in_runs(x)[0]:.0f} %, {in_runs(x)[1]} days | the same days in random order {shuffled(x)[0]:.0f} %, {shuffled(x)[1]:.0f} days | "
                  f"every fifth day only, in runs of 2+: {np.mean([v[0] for v in five]):.0f} %, in random order {np.mean(alone):.0f} %")
    for s in gain:
        x = res["MASTER", s, 100]
        r = runs(x).nsmallest(8, "sum").sort_values("first")
        rows = []
        for _, v in r.iterrows():
            z = slice(v["first"], v["last"])
            row = {"from": v["first"].date(), "days": v["days"], "all coins": base[s].loc[z].mean(), "coins moved 5d %": moved.loc[z].mean(),
                   "won %": 100 * (gain[s].loc[z].where(ok.loc[z]) > 0).sum().sum() / ok.loc[z].sum().sum()}
            for n in names:
                y = res[n, s, 10].loc[z]
                o = res[n, "sell" if s == "buy" else "buy", 10].loc[z]
                row |= {f"{n} 10 %": y.mean(), f"{n} added": (y - base[s].loc[z]).mean(), f"{n} both sides": ((y + o) / 2).mean()}
            rows.append(row)
        print(f"\n  the eight worst runs of all {s}s, % a trade\n" + pd.DataFrame(rows).round(2).to_string(index=False))

    print("\n3. IS THE RANKING WRONG THEN? rank IC of the day (score against the buy's net); both = mean of buys and sells at 10 %")
    ic = {n: sigs[n][0].where(ok).rank(axis=1).corrwith(gain["buy"].where(ok).rank(axis=1), axis=1) for n in names}
    both = {n: (res[n, "buy", 10] + res[n, "sell", 10]) / 2 for n in names}
    for n in names:
        i = both[n].index
        for lab, g in (("all days", slice(None)), ("days all buys lose", base["buy"].reindex(i) < 0), ("days all sells lose", base["sell"].reindex(i) < 0),
                       ("inside runs of 5+ lost buy days", _inside(base["buy"].reindex(i))), ("inside runs of 5+ lost sell days", _inside(base["sell"].reindex(i)))):
            v, w = ic[n].reindex(i)[g], both[n][g]
            print(f"  {n:6s} {lab:34s} {len(v):5d} days | IC {v.mean():+.3f}, above 0 on {100 * (v > 0).mean():.0f} % | both sides {w.mean():+.2f} % a trade, days lost {100 * (w < 0).mean():.0f} %")

    print("\n   every fifth of the ranking inside those runs, % a trade before the choice of a share (1 the weakest, 5 the strongest)")
    for n in names:
        fifth = np.ceil(5 * sigs[n][0].where(ok).rank(axis=1, pct=True))
        for side in gain:
            z = _inside(base[side].reindex(both[n].index)).reindex(days, fill_value=False)
            v = [gain[side].where(fifth == k).mean(axis=1)[z].mean() for k in range(1, 6)]
            print(f"  {n:6s} {side}s in runs of 5+ days that lost for all {side}s: " + "  ".join(f"{x:+.2f}" for x in v))

    print("\n   single days inside such runs, the middle day of the two longest runs of each side in each half")
    rows = []
    for side in gain:
        for h in HALVES.values():
            r = runs(base[side].loc[h])
            for _, v in r.nlargest(2, "days").sort_values("first").iterrows():
                d = v["first"] + pd.Timedelta(days=int(v["days"]) // 2)
                row = {"side": side, "day": d.date(), "run": v["days"], "coins": int(ok.loc[d].sum()), "coins that rose %": 100 * (c["m"]["px"].shift(-H) / c["m"]["px"] > 1).loc[d][ok.loc[d]].mean(),
                       "moved %": moved[d], "all": base[side][d]}
                rows.append(row | {f"{n} {t}": x for n in names for t, x in (("10 %", res[n, side, 10][d]), ("both", both[n][d]))})
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    print("\n4. TRUE FAILURES: both sides together lose")
    if len(names) == 2:
        j = both["MASTER"].index.intersection(both["MANY"].index)
        print(f"  correlation of MASTER's and MANY's days, both sides: {both['MASTER'][j].corr(both['MANY'][j]):+.2f}; MANY also loses on "
              f"{100 * (both['MANY'][j][both['MASTER'][j] < 0] < 0).mean():.0f} % of MASTER's lost days")
    for n in names:
        x = both[n]
        print(f"  {n}: real runs {in_runs(x)[0]:.0f} % / longest {in_runs(x)[1]}, random order {shuffled(x)[0]:.0f} % / {shuffled(x)[1]:.0f}")
        q = pd.cut(moved.reindex(x.index), [-np.inf, -10, -4, 0, 4, 10, np.inf])
        print("   by what the coins did in the five days (known only afterwards)\n" + pd.DataFrame({"days": q.value_counts(sort=False), "buys": res[n, "buy", 10].groupby(q, observed=False).mean(),
              "sells": res[n, "sell", 10].groupby(q, observed=False).mean(), "both": x.groupby(q, observed=False).mean(), "both lost %": 100 * (x < 0).groupby(q, observed=False).mean()}).round(2).to_string())
        top = runs(x).nsmallest(8, "sum").sort_values("first")
        b, s = picks(sigs[n][0], ok, risk, 10)
        rows = []
        for _, v in top.iterrows():
            z = slice(v["first"], v["last"])
            i = days.slice_indexer(z.start, z.stop)
            out = {}
            for lab, on, g in (("buys", b, "buy"), ("sells", s, "sell")):
                p = gain[g].iloc[i].where(on[i]) / np.maximum(1, on[i].sum(1, keepdims=True))
                w = p.sum(min_count=1).nsmallest(3) / len(p)
                out[lab] = ", ".join(f"{k[:-4]} {t:+.1f}" for k, t in w.items())
            rows.append({"from": v["first"].date(), "days": v["days"], "both": x.loc[z].mean(), "buys": res[n, "buy", 10].loc[z].mean(), "sells": res[n, "sell", 10].loc[z].mean(),
                         "coins moved 5d %": moved.loc[z].mean(), "worst buys": out["buys"], "worst sells": out["sells"]})
        print("   its worst runs\n" + pd.DataFrame(rows).round(2).to_string(index=False))

    print("\n5. KNOWN BEFORE? rank correlation with what follows, by half; [interval] over all days at 1 - 0.05 / 15")
    for lab, y, n in (("all buys (the market)", base["buy"], "MASTER"), *((f"{n}, both sides 10 %", both[n], n) for n in names)):
        k = known(c, sigs[n][1], base, both[n], y.index)
        print(f"  against {lab}")
        for col in k:
            g = k[col].notna() & y.notna()
            h = [k[col][g].loc[v].corr(y[g].loc[v], method="spearman") for v in HALVES.values()]
            r, lo, hi = boot_corr(k[col][g].to_numpy(), y[g].to_numpy(), 1 - 0.05 / k.shape[1])
            print(f"    {col:52s} {r:+.2f} [{lo:+.2f}, {hi:+.2f}]  halves {h[0]:+.2f} {h[1]:+.2f}  {'COUNTS' if lo * hi > 0 and h[0] * h[1] > 0 else ''}")

    print("\n6. WHY THE CHOICE ITSELF LOSES IN A RISE (added after 1 to 5 were seen for MASTER; information)")
    lc = np.log(c["m"]["c"]).diff()
    b60 = lc.where(uni).mean(axis=1)
    beta = lc.rolling(60, min_periods=40).cov(b60).div(b60.rolling(60, min_periods=40).var(), axis=0).loc[days]
    q = lambda i: pd.cut(moved.reindex(i), [-np.inf, -10, -4, 4, 10, np.inf])  # noqa: E731
    for n in names:
        on, i = picks(sigs[n][0], ok, risk, 10), both[n].index
        tilt = {lab: {side: v.where(o).mean(axis=1).reindex(i).mean() for side, o in zip(("buys", "sells"), on, strict=True)} for lab, v in
                (("beta", beta), ("volatility's place in the day", c["coin"]["vol60"].loc[days].where(ok).rank(axis=1, pct=True)),
                 ("30-day move's place", c["coin"]["ret30"].loc[days].where(ok).rank(axis=1, pct=True)))}
        print(f"  {n}: " + "; ".join(f"{k}: bought {v['buys']:.2f}, sold {v['sells']:.2f}" for k, v in tilt.items()))
        w = B.weights(sigs[n][0].reindex(uni.index), c["m"], uni, 0.10, hold=1).loc[i]
        w = Z.filtered(w, risk.loc[i].to_numpy())[0]               # the riskiest fifth of the sells out, the leg scaled back
        g = (w.clip(lower=0) * gain["buy"].loc[i].fillna(0)).sum(axis=1) + (-w.clip(upper=0) * gain["sell"].loc[i].fillna(0)).sum(axis=1)
        desk = g / w.abs().sum(axis=1)
        print(pd.DataFrame({"days": q(i).value_counts(sort=False), "equal amounts": both[n].groupby(q(i), observed=False).mean(), "lost %": 100 * (both[n] < 0).groupby(q(i), observed=False).mean(),
                            "the desk's balanced book": desk.groupby(q(i), observed=False).mean(), "lost % ": 100 * (desk < 0).groupby(q(i), observed=False).mean()}).round(2).to_string())
        print(f"   all days: equal {both[n].mean():+.2f}, lost {100 * (both[n] < 0).mean():.0f} %; balanced {desk.mean():+.2f}, lost {100 * (desk < 0).mean():.0f} %, longest run {in_runs(desk)[1]}; "
              f"correlation with the market's five days: equal {both[n].corr(moved.reindex(i)):+.2f}, balanced {desk.corr(moved.reindex(i)):+.2f}; day results' spread: buys "
              f"{res[n, 'buy', 10].std():.2f}, sells {res[n, 'sell', 10].std():.2f}, equal {both[n].std():.2f}, balanced {desk.std():.2f}")


def _inside(x: pd.Series, least: int = 5) -> pd.Series:
    lost = x < 0
    g = (lost != lost.shift()).cumsum()
    return lost & (g.map(g.value_counts()) >= least)


if __name__ == "__main__":
    main()
