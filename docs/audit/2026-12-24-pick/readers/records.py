"""Information (owner 2026-12-25: test any model by buys, sells or both, any share of its coins): what every choice of the phone app did on
2023-01-08 .. 2026-06-08, every day judged by a model that had not seen it. The coins are chosen by the app's own code
(``apps/xs-trader/app/sizing.py``). ``python records.py ROOT MASTER.npz RISK.pkl PANEL.parquet IR.parquet MANY_DIR OUT.json``.
MASTER.npz: the recorded walk-forward scores; RISK.pkl: SHORTRISK's walk-forward risk; MANY_DIR: ``QUARTER_sSEED.npy`` of
``many_train.py``, or of ``docs/audit/2026-12-25-phone-many/readers/scores_abs.py`` with its ``centres.json`` (the MANY that leans: the
forecasts, and a coin is called up above the centre of its seed and quarter). In at 04:00 UTC, out after five days or at 3 ATR, 0.16 % of cost and the funding paid; a fifth of the capital a day.
net: % a trade; won: % of trades; year: % of capital a year, not compounded; fall: the largest from a top, each day booked whole;
100: the capital was gone on the way (the size of a trade does not shrink with the account)."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2] / "2026-12-24-entry-filters" / "readers"), "lab/xs", str(HERE.parents[4] / "apps" / "xs-trader")]
import entry_filters as E  # noqa: E402
import xs_pick as K  # noqa: E402

from app.models import DAILY, sides  # noqa: E402
from app.sizing import choose  # noqa: E402

X, W = E.X, E.W
FIRST, LAST = pd.Timestamp("2023-01-08"), pd.Timestamp("2026-06-08")
SHARES = (0, 5, 10, 20, 100)
DAYS: list = []


def place(score: pd.DataFrame) -> np.ndarray:
    n = score.notna().sum(axis=1)
    return score.rank(axis=1, method="first").sub(.5).div(n, axis=0).to_numpy()


def one(job: tuple) -> tuple:
    model, side, share = job
    pay, net, won, n = [], [], [], []
    for rows, gain in DAYS:
        got = [(r["weight"], gain[r["coin"]][r["weight"] < 0]) for r in choose(rows, model, side, share) if r["weight"]]
        w, g = np.array([k for k in got if np.isfinite(k[1])]).reshape(-1, 2).T
        pay.append((np.abs(w) * g).sum() / 5)
        net.append(g.sum())
        won.append((g > 0).sum())
        n.append(len(g))
    book = 1 + np.cumsum(pay)
    fall = (1 - book / np.maximum.accumulate(np.r_[1, book])[1:]).max()
    year = pd.Series(pay, pd.date_range(FIRST, LAST)).groupby(lambda d: d.year).sum()
    return job, {"net": round(100 * sum(net) / sum(n), 2), "won": round(100 * sum(won) / sum(n)), "fall": round(100 * min(fall, 1)),
                 "year": round(100 * float(np.sum(pay)) * 365.25 / len(pay))}, sum(n) / len(n), [round(100 * v) for v in year]


def master_side(runs: Path, uni: pd.DataFrame) -> tuple:
    """The MASTER that leans, by day and coin, from the training runs' own saved scores (``masterabs_sN/QUARTER/e024.npz``: ``test``
    and ``val``, days x the coins of the universe): the mean of the seeds' percentile ranks, and the share of seeds calling up."""
    ranks, calls = {}, {}
    for f in sorted(runs.glob("masterabs_s*/*/e024.npz")):
        q = pd.Period(f.parent.name)
        d = uni.index[(uni.index >= q.start_time) & (uni.index <= q.end_time)]
        z = np.load(f)
        test, val = z["test"].astype(np.float32), z["val"].astype(np.float64)
        centre = np.nanmean(np.nanmean(val, axis=1))
        ranks.setdefault(q, []).append(pd.DataFrame(test, d, uni.columns).rank(axis=1, pct=True))
        calls.setdefault(q, []).append(pd.DataFrame(test > centre, d, uni.columns).where(np.isfinite(test)))
    both = [pd.concat([sum(v) / len(v) for _, v in sorted(got.items())]).reindex(uni.index) for got in (ranks, calls)]
    return both[0], both[1].to_numpy(float)


def load() -> tuple:
    """Fills DAYS from the files of the command line; the candles, the universe and every model's places."""
    root = Path(sys.argv[1])
    m = X.load(str(root))
    uni = X.universe(m)
    score = {"master": W.load_scores(sys.argv[2], uni)[0]["MASTER"]}
    grid, calls, many = {}, {}, Path(sys.argv[6])
    centres = json.loads((many / "centres.json").read_text()) if (many / "centres.json").exists() else {}
    for f in sorted(many.glob("*_s*.npy")):
        (name, seed), v = f.stem.split("_"), np.load(f)
        q = pd.Period(name)
        d = uni.index[(uni.index >= q.start_time) & (uni.index <= q.end_time)]
        grid.setdefault(q, []).append(pd.DataFrame(v, d, uni.columns).rank(axis=1, pct=True))
        if centres:
            calls.setdefault(q, []).append(pd.DataFrame(v > centres[name][seed], d, uni.columns).where(np.isfinite(v)))
    score["many"] = pd.concat([sum(v) / len(v) for _, v in sorted(grid.items())]).reindex(uni.index)
    for n, f in zip(("panel", "ir"), sys.argv[4:6], strict=True):
        t = pd.read_parquet(f)
        score[n] = t[t["end_time"].dt.hour == 0].pivot(index="end_time", columns="coin", values="mu").reindex(index=uni.index, columns=uni.columns)
    up = {}
    if calls:
        up["many"] = pd.concat([sum(v) / len(v) for _, v in sorted(calls.items())]).reindex(uni.index).to_numpy(float)
    if len(sys.argv) > 8:
        score["masterside"], up["masterside"] = master_side(Path(sys.argv[8]), uni)
    at = {n: place(score[n]) for n in DAILY if n in score}
    lc = np.log(m["c"])
    r = lc.diff()
    vol, b = r.rolling(60, min_periods=40).std(), r.where(uni).mean(axis=1)
    beta = r.rolling(60, min_periods=40).cov(b).div(b.rolling(60).var(), axis=0)
    risk, atr, close = pd.read_pickle(sys.argv[3])["risk"]["up"], K.atr(m), m["c"]
    risk = risk.reindex(index=uni.index, columns=uni.columns).to_numpy() if hasattr(risk, "reindex") else np.asarray(risk)
    seen = sum(np.isfinite(v) for v in at.values()) > 0
    ok = seen & np.isfinite(atr.to_numpy()) & np.isfinite(close.to_numpy())
    span = np.flatnonzero((uni.index >= FIRST) & (uni.index <= LAST))
    keep = pd.DataFrame(ok, uni.index, uni.columns).astype(float)
    gain = []
    for q in (1, -1):
        e = K.entries(q * keep, q * keep, m, FIRST)
        t = K.results(e[e["day"] <= LAST], m, root)[1]
        gain.append(t[t["whole"]].pivot(index="day", columns="coin", values="net").reindex(index=uni.index, columns=uni.columns).to_numpy())
    num = {"risk": risk, "vol": vol.to_numpy(), "beta": beta.to_numpy(), "atr": atr.to_numpy(), "close": close.to_numpy()}
    names = list(uni.columns)
    for d in span:
        rows = [{"coin": names[j], "at": {n: float(v[d, j]) for n, v in at.items() if np.isfinite(v[d, j])},
                 **{k: float(v[d, j]) if np.isfinite(v[d, j]) else None for k, v in num.items()}} for j in np.flatnonzero(ok[d])]
        for r, j in zip(rows, np.flatnonzero(ok[d]), strict=True):
            r["up"] = {n: float(v[d, j]) for n, v in up.items() if np.isfinite(v[d, j])}
        DAYS.append((rows, {names[j]: (gain[0][d, j], gain[1][d, j]) for j in np.flatnonzero(ok[d])}))
    return m, uni, at, span


def main() -> None:
    _, _, at, span = load()
    print({n: f"{np.isfinite(v[span]).any(1).mean():.0%} of the days, {np.isfinite(v[span]).sum(1).mean():.0f} coins" for n, v in at.items()})
    out: dict = {}
    with Pool(4) as p:
        for (n, s, k), v, many, year in p.imap(one, [(n, s, k) for n in (*at, "all") for s in sides(n) for k in SHARES]):
            out.setdefault(n, {}).setdefault(s, {})[str(k)] = v
            print(f"{n:6s} {s:4s} {k:3d} % | {many:5.1f} a day | net {v['net']:+.2f} % a trade, won {v['won']} % | {v['year']:+4d} % a year, "
                  f"fall {v['fall']:3d} % | by year {' '.join(f'{x:+d}' for x in year)}", flush=True)
    # PANEL's own rule, measured apart (panel_line.txt)
    out["panel8"] = {"buy": {"rule": {"net": 0.15, "won": 53, "fall": 20, "year": 17}}}
    Path(sys.argv[7]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
