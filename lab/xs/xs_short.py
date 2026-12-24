"""The second paper book, SHORTRISK (docs/audit/2026-12-24-shortrisk-paper/PREREGISTERED.md): the frozen MASTER with the
fifth of its shorts that a frozen risk model finds most likely to jump taken out, beside the same book unfiltered.
No money, no orders.

``python lab/xs/xs_short.py ROOT [--ledger docs/paper/shortrisk] [--start 2026-12-25] [--end DAY] [--no-fetch]``
ROOT may be the one ``xs_paper.py`` has just filled (then ``--no-fetch``).
The same run keeps the third book, PICK (``xs_pick.py``, ledger ``--pick docs/paper/pick``), from the same day's trades.
``... ROOT --freeze`` trained ``frozen_shortrisk/up_shock.txt`` once; it refuses to do it again."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_fetch as F  # noqa: E402
import xs_pick as K  # noqa: E402
import xs_run as R  # noqa: E402

MODEL = Path(__file__).parent / "frozen_shortrisk" / "up_shock.txt"
SHOCK, DROP, TREES = 0.20, 0.20, 150
AGE = 200                                                          # the paper ROOT holds only 210 days before the start
PAR = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 500, "feature_fraction": 0.8,
       "lambda_l2": 10, "verbosity": -1, "num_threads": 2, "seed": 0, "deterministic": True, "force_row_wise": True}


def features(m: dict, uni: pd.DataFrame, free: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Known at the decision, (days, coins, 13). The market columns come from the ``free`` (never sealed) coins."""
    lc, r, open_ = np.log(m["c"]), m["c"].pct_change(fill_method=None), uni & free
    basket = r.where(open_).mean(axis=1)
    over = r.sub(basket, axis=0).abs()
    fund, qv = m["fund"].shift(2).rolling(7).mean(), m["qv"].rolling(30, min_periods=25).median()
    coin = {"age": m["c"].notna().cumsum().clip(upper=AGE), "turnover": qv,
            "vol60": lc.diff().rolling(60, min_periods=40).std(), "ret5": lc.diff(5), "ret30": lc.diff(30),
            "funding": fund, "vol_spike": m["qv"] / qv, "maxmove30": over.rolling(30, min_periods=25).max()}
    day = {"basket30": basket.rolling(30).sum(), "basketvol20": basket.rolling(20).std(),
           "dispersion": lc.diff(5).where(open_).std(axis=1),
           "shocks7": (over > SHOCK).where(open_).mean(axis=1).rolling(7).mean(),
           "funding_mean": fund.where(open_).mean(axis=1)}
    x = [v.where(uni).to_numpy(np.float32) for v in coin.values()]
    x += [np.repeat(v.to_numpy(np.float32)[:, None], uni.shape[1], 1) for v in day.values()]
    return [*coin, *day], np.stack(x, axis=2)


def shocks(m: dict, uni: pd.DataFrame) -> pd.DataFrame:
    """A daily move of more than 20 % over the basket inside the hold."""
    ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
    over = ret.sub(ret.where(uni).mean(axis=1).fillna(0.0), axis=0)
    return pd.concat([over.shift(-i) for i in range(B.HOLD)]).groupby(level=0).max() > SHOCK


def filtered(raw: pd.DataFrame, risk: np.ndarray, drop: float = DROP) -> tuple[pd.DataFrame, np.ndarray]:
    """``raw``: the weights of one day's decisions. The shorts without the ``drop`` riskiest, scaled back to the
    leg's gross; and which coins were dropped. The longs stay as they are."""
    w = raw.to_numpy()
    short = np.where(w < 0, np.nan_to_num(risk, nan=-1.0), np.nan)
    out = pd.DataFrame(short).rank(axis=1, pct=True, method="first").to_numpy() > 1 - drop
    kept = np.where((w < 0) & ~out, w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(w < 0, w, 0.0).sum(1, keepdims=True) / kept.sum(1, keepdims=True)
    return pd.DataFrame(np.where(w > 0, w, kept * np.nan_to_num(scale)), raw.index, raw.columns), out


def books(sig: pd.DataFrame, m: dict, uni: pd.DataFrame, risk: np.ndarray, share: float = B.SHARE) -> dict:
    raw = B.weights(sig, m, uni, share, hold=1)
    cut, out = filtered(raw, risk)
    return {"base": raw.rolling(B.HOLD, min_periods=1).mean(), "short": cut.rolling(B.HOLD, min_periods=1).mean(),
            "raw": raw, "cut": cut, "out": out}


def freeze(root: str) -> None:
    import lightgbm as lgb
    if MODEL.exists():
        raise SystemExit(f"frozen already: {MODEL}")
    m = X.load(root)                                               # unsealed coins, days before 2026-07-01
    uni = X.universe(m)
    names, x = features(m, uni, np.ones(uni.shape[1], bool))
    k = uni.to_numpy() & (uni.index < X.HOLDOUT - pd.Timedelta(days=B.HOLD + 2))[:, None]
    y = shocks(m, uni).to_numpy()
    MODEL.parent.mkdir(exist_ok=True)
    lgb.train(PAR, lgb.Dataset(x[k], y[k].astype(float), feature_name=names), TREES).save_model(MODEL)
    print(f"{k.sum()} coin-days, shocks {100 * y[k].mean():.2f} %, last day {uni.index[k.any(1)].max().date()}")


def predict(m: dict, uni: pd.DataFrame, free: np.ndarray, start: pd.Timestamp) -> np.ndarray:
    import lightgbm as lgb
    net = lgb.Booster(model_file=str(MODEL))
    names, x = features(m, uni, free)
    if net.feature_name() != names:
        raise SystemExit("the features are not the ones the risk model was trained on")
    k, risk = uni.to_numpy() & (uni.index >= start)[:, None], np.full(uni.shape, np.nan)
    risk[k] = net.predict(x[k])
    return risk


def record(f: Path, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Append the new days to the ledger ``f``; a recorded day is never changed."""
    import xs_paper as P
    if f.exists():
        old = pd.read_csv(f, parse_dates=["day"])
        both = old.merge(new, on=keys, suffixes=("", "_now"))
        v = old.columns[-1]
        print(f"{f.name}: recorded rows {len(old)}, found again {len(both)}, largest change "
              f"{(both[v].astype(float) - both[v + '_now'].astype(float)).abs().max():.1e}")
        new = P.add_days(old, new)
    new.to_csv(f, index=False)
    return new


def report(days: pd.DataFrame, picks: pd.DataFrame, m: dict, uni: pd.DataFrame) -> None:
    """The numbers of the registered rules, from the recorded rows."""
    n = days.pivot(index="day", columns="book", values="net") * 100
    for u in ("all", "open"):
        d = n[f"{u}_short"] - n[f"{u}_base"]
        eq = (1 + n[f"{u}_short"] / 100).cumprod()
        print(f"{u}: {len(d)} days, net short-filter {n[f'{u}_short'].mean():+.3f}, base {n[f'{u}_base'].mean():+.3f}, "
              f"difference {d.mean():+.4f} % a day, largest fall "
              f"{(1 - eq / eq.cummax().clip(lower=1)).max() * 100:.1f} %")
    done = picks[picks["day"] + (B.HOLD + 1) * X.DAY <= m["px"].index[-1]]
    if len(done):
        hit = shocks(m, uni).stack().rename("hit").rename_axis(["day", "coin"]).reset_index()
        t = done.merge(hit, on=["day", "coin"]).groupby(["book", "dropped"])["hit"].agg(["mean", "sum", "size"])
        print("share of the shorts that met a shock (whole holds only)\n" + t.round(4).to_string())
    print("days not final", int((~days.loc[days["book"] == "all_short", "final"]).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--ledger", type=Path, default=Path("docs/paper/shortrisk"))
    ap.add_argument("--pick", type=Path, default=Path("docs/paper/pick"))
    ap.add_argument("--start", default="2026-12-25")
    ap.add_argument("--end", default=str((pd.Timestamp.now("UTC").tz_localize(None).normalize() - X.DAY).date()))
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--positions-only", action="store_true", help="for the check of the runner: no result is computed")
    a = ap.parse_args()
    if a.freeze:
        return freeze(str(a.root))
    import xs_paper as P
    start, last = pd.Timestamp(a.start), pd.Timestamp(a.end)
    if not a.no_fetch:
        P.fetch(a.root, start - pd.Timedelta(days=P.WARM), last)
    m, uni, names, x, _ = R.prepare(str(a.root), Path("."), holdout=True)
    first = start - pd.Timedelta(days=B.HOLD - 1)
    ranks = P.signal(m, uni, x, names, np.flatnonzero(uni.index >= first))
    sig = sum(ranks[1:], ranks[0]) / len(ranks)
    free = ~uni.columns.isin(json.loads(F.HOLDOUT.read_text())["sealed"])
    risk, pos, picks = predict(m, uni, free, first), [], []
    for u, k in (("all", uni), ("open", uni & free)):
        b = books(sig, m, k, risk, P.SHARES[u])
        if u == "all":
            new = K.entries(b["raw"], b["cut"], m, start)
        for name in ("base", "short"):
            w = b[name].loc[start:].stack().rename("w").rename_axis(["day", "coin"]).reset_index()
            pos.append(w[w["w"].round(8) != 0].assign(book=f"{u}_{name}", w=lambda t: t["w"].round(8)))
        d, j = np.nonzero((b["raw"].to_numpy() < 0) & (uni.index >= start)[:, None])
        picks.append(pd.DataFrame({"day": uni.index[d], "book": u, "coin": uni.columns[j], "risk": risk[d, j].round(6),
                                   "dropped": b["out"][d, j].astype(int)}))
    a.ledger.mkdir(parents=True, exist_ok=True)
    a.pick.mkdir(parents=True, exist_ok=True)
    pos = record(a.ledger / "positions.csv", pd.concat(pos, ignore_index=True)[["day", "book", "coin", "w"]],
                 ["day", "book", "coin"])
    picks = record(a.ledger / "shorts.csv", pd.concat(picks, ignore_index=True), ["day", "book", "coin"])
    new = record(a.pick / "entries.csv", new, ["day", "book", "coin"])
    if a.positions_only:
        return
    paid = [p.stem.rsplit("-fundingRate-", 1)[1] for p in (a.root / "zip").glob("BTCUSDT-fundingRate-*.zip")]
    res = P.results(pos, m, max(map(pd.Period, paid)))
    res.to_csv(a.ledger / "days.csv", index=False)
    report(res, picks, m, uni)
    res, trades = K.results(new, m, a.root, max(map(pd.Period, paid)))
    res.to_csv(a.pick / "days.csv", index=False)
    trades.to_csv(a.pick / "trades.csv", index=False)
    print("\nPICK, the third book")
    K.report(res, trades)


if __name__ == "__main__":
    main()
