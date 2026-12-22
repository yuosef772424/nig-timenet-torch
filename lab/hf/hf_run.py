"""HF1 walk-forward: A (direction) -> candidates -> C (judge) -> the book. ``python lab/hf/hf_run.py RAW OUT --h 4h``.

The holdout (2026-07-01 on) is cut off the candles BEFORE any feature is computed unless ``--holdout`` is given."""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hf_data as D  # noqa: E402
import hf_sim as X  # noqa: E402

A_PARAMS = {"objective": "l2", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 2000, "max_bin": 63,
            "feature_fraction": 0.4, "bagging_fraction": 0.3, "bagging_freq": 1, "lambda_l2": 10.0, "verbosity": -1}
C_PARAMS = {**A_PARAMS, "num_leaves": 15, "min_data_in_leaf": 500, "bagging_fraction": 0.5}
ROUNDS_A, ROUNDS_C = 250, 150
PER_DAY, SLOT, SIGMA0, TOP = 10.0, 0.10, 0.002, 3
CAP = 0                              # open trades a side; 0 = no cap (HF1, HF2)
FIRST_A, FIRST_TEST = pd.Period("2023Q3"), pd.Period("2024Q1")


def fit(params: dict, x: np.ndarray, y: np.ndarray, rounds: int, seed: int):
    import lightgbm as lgb
    p = {**params, "seed": seed, "num_threads": 1}
    return lgb.train(p, lgb.Dataset(x, y, free_raw_data=True), rounds)


class Panel:
    """Features, labels and decision times of one horizon, rows = decision x coin."""

    def __init__(self, raw: str, h: str, holdout: bool):
        self.load(raw, holdout)
        self.set_horizon(h)

    def load(self, raw: str, holdout: bool) -> None:
        times, g = D.load_grid(raw)
        if not holdout:
            keep = times < D.HOLDOUT
            times, g = times[keep], {k: v[keep] for k, v in g.items()}
        self.times, self.g = times, g
        self.at = D.decisions(times)
        f, self.sigma = D.features(times, g, self.at)
        self.names = list(f)
        self.x = np.stack([f[k].astype(np.float32) for k in self.names], axis=2)
        self.when = times[self.at]
        self.q = self.when.to_period("Q")

    def set_horizon(self, h: str) -> None:
        self.bars = D.HORIZONS[h]
        self.y = D.label(self.g, self.at, self.sigma, self.bars)
        self.ends = self.when + pd.Timedelta(minutes=5 * (self.bars + 4))

    def rules(self) -> dict[str, np.ndarray]:
        col = self.names.index
        return {"REV": -self.x[:, :, col("rel_1h")], "MOM": self.x[:, :, col("rel_24h")]}


def _quarter(q: pd.Period) -> np.ndarray:
    p, y, seed, months = _JOB
    tr = np.asarray(p.ends < q.start_time - pd.Timedelta(days=1))
    if months:
        tr &= np.asarray(p.when >= q.start_time - pd.DateOffset(months=months))
    te = np.asarray(p.q == q)
    good = np.isfinite(y) & tr[:, None]
    m = fit(A_PARAMS, p.x[good], y[good], ROUNDS_A, seed)
    return m.predict(p.x[te].reshape(-1, p.x.shape[2]), num_threads=1).reshape(te.sum(), -1)


def train_a(p: Panel, seed: int, shuffle: bool = False, months: int = 0, workers: int = 1) -> np.ndarray:
    """Out-of-sample direction scores, quarter by quarter, expanding window (or the trailing ``months``), one day of
    embargo. Quarters run in ``workers`` forked processes that share the panel."""
    global _JOB
    score, y = np.full(p.y.shape, np.nan), p.y
    if shuffle:
        rng = np.random.default_rng(seed)
        y = np.take_along_axis(y, rng.random(y.shape).argsort(axis=1), axis=1)
    _JOB = (p, y, seed, months)
    qs = list(pd.period_range(FIRST_A, p.q[-1], freq="Q"))
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_quarter, qs[::-1], chunksize=1)[::-1]
    else:
        parts = [_quarter(q) for q in qs]
    for q, v in zip(qs, parts, strict=True):
        score[np.asarray(p.q == q)] = v
    score[~np.isfinite(p.sigma)] = np.nan
    return score


def rank_ic(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    a, b = pd.DataFrame(np.where(np.isfinite(y), score, np.nan)), pd.DataFrame(np.where(np.isfinite(score), y, np.nan))
    return a.rank(axis=1).corrwith(b.rank(axis=1), axis=1).to_numpy()


def candidates(p: Panel, score: np.ndarray, ex: X.Exec) -> pd.DataFrame:
    """The TOP longs and shorts of each decision with their simulated outcome."""
    s = score - np.nanmean(score, axis=1, keepdims=True)
    rows = np.flatnonzero(np.isfinite(s).sum(axis=1) >= 2 * TOP + 2)
    order = np.argsort(np.where(np.isfinite(s[rows]), s[rows], 0.0), axis=1)
    j = np.concatenate([order[:, :TOP], order[:, -TOP:]], axis=1)
    side = np.tile([-1] * TOP + [1] * TOP, (len(rows), 1))
    d = pd.DataFrame({"r": np.repeat(rows, 2 * TOP), "j": j.ravel(), "side": side.ravel()})
    d["edge"] = d["side"] * s[d["r"], d["j"]]
    d = d[d["edge"] > 0].reset_index(drop=True)
    d["i"], d["sigma"], d["time"] = p.at[d["r"]], p.sigma[d["r"], d["j"]], p.when[d["r"]]
    d["q"] = p.q[d["r"]]
    return outcome(p, d, ex)


def outcome(p: Panel, d: pd.DataFrame, ex: X.Exec) -> pd.DataFrame:
    a = [d[k].to_numpy() for k in ("i", "j", "side", "sigma")]
    d = d.assign(**X.simulate(p.g, *a, p.bars, ex))
    d["tg0"] = X.taker_gross(p.g, *a[:3], p.bars, 0)
    d["tg1"] = X.taker_gross(p.g, *a[:3], p.bars, 1)
    d["w"] = np.clip(SIGMA0 / d["sigma"], 0.3, 3.0)
    return d


def judge(p: Panel, d: pd.DataFrame, seed: int, months: int = 0) -> pd.DataFrame:
    """C: the net P&L of the submitted order in sigma units (0 when unfilled), learned on A's out-of-sample picks. Each
    model leaves out the quarter before its test quarter; that quarter fits the cut-off."""
    side = d["side"].to_numpy()[:, None]
    x = p.x[d["r"], d["j"]]
    x = np.column_stack([x, x * side, d["edge"], side])
    y = np.clip(d["net"] / (d["sigma"] * np.sqrt(p.bars)), -4, 4).to_numpy()
    out = []
    end = d["time"] + pd.Timedelta(minutes=5 * (p.bars + 4))
    for q in pd.period_range(FIRST_TEST, p.q[-1], freq="Q"):
        tr = (end < (q - 1).start_time - pd.Timedelta(days=1)).to_numpy()
        if months:
            tr = tr & (d["time"] >= (q - 1).start_time - pd.DateOffset(months=months)).to_numpy()
        m = fit(C_PARAMS, x[tr], y[tr], ROUNDS_C, seed)
        for part, sel in (("cut", (d["q"] == q - 1).to_numpy()), ("test", (d["q"] == q).to_numpy())):
            out.append(d[sel].assign(s=m.predict(x[sel], num_threads=1), fold=str(q), part=part))
    return pd.concat(out)


def as_folds(d: pd.DataFrame) -> pd.DataFrame:
    """A alone (or a rule): the same layout as ``judge`` with the score as its own judge."""
    out = []
    for q in pd.period_range(FIRST_TEST, d["q"].max(), freq="Q"):
        for part, k in (("cut", q - 1), ("test", q)):
            out.append(d[d["q"] == k].assign(s=lambda z: z["edge"], fold=str(q), part=part))
    return pd.concat(out)


def capped(d: pd.DataFrame, cap: int, alive: int = X.JUDGED.alive) -> pd.DataFrame:
    """``one_per_coin`` with at most ``cap`` open trades a side. An unfilled order holds its place while it is alive:
    whether an order will fill is not known when it is sent."""
    d = d.sort_values(["i", "s"], ascending=[True, False])
    busy, slots, keep = np.zeros(len(D.COINS)), {-1: [], 1: []}, []
    cols = (d[k].to_numpy() for k in ("i", "j", "side", "exit", "filled"))
    for i, j, side, e, filled in zip(*cols, strict=True):
        slots[side] = [x for x in slots[side] if x > i]
        sent = busy[j] <= i and len(slots[side]) < cap
        if sent:
            busy[j] = e + 1 if filled else i + alive
            slots[side].append(busy[j])
        keep.append(sent and filled)
    return d[np.array(keep, bool)]


def one_per_coin(d: pd.DataFrame) -> pd.DataFrame:
    """Filled trades, skipping a coin that still holds one."""
    if CAP:
        return capped(d, CAP)
    d = d[d["filled"]].sort_values(["i", "s"], ascending=[True, False])
    busy, keep = np.zeros(len(D.COINS)), []
    for i, j, e in zip(d["i"].to_numpy(), d["j"].to_numpy(), d["exit"].to_numpy(), strict=True):
        keep.append(busy[j] <= i)
        if keep[-1]:
            busy[j] = e + 1
    return d[np.array(keep, bool)]


def book(d: pd.DataFrame) -> pd.DataFrame:
    """The trades of every test quarter; the cut-off gives PER_DAY filled trades a day on the quarter before."""
    out = []
    for _, z in d.groupby("fold", sort=True):
        cut, test = z[z["part"] == "cut"], z[z["part"] == "test"]
        days = max(cut["time"].dt.normalize().nunique(), 1)
        lo, hi = 0.0, 1.0
        for _ in range(9):
            mid = (lo + hi) / 2
            n = len(one_per_coin(cut[cut["s"] >= cut["s"].quantile(mid)])) / days
            lo, hi = (mid, hi) if n > PER_DAY else (lo, mid)
        out.append(one_per_coin(test[test["s"] >= cut["s"].quantile(hi)]))
    return pd.concat(out)


def day_pnl(t: pd.DataFrame, p: Panel, col: str = "net") -> pd.Series:
    days = pd.date_range(FIRST_TEST.start_time, p.times[-1].normalize(), freq="D")
    leave = p.times[np.minimum(t["exit"], len(p.times) - 1)].normalize()
    return (t[col] * t["w"] * SLOT).groupby(leave).sum().reindex(days, fill_value=0.0)


def block_ci(x: np.ndarray, block: int = 5, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng, n = np.random.default_rng(seed), len(x)
    starts = rng.integers(0, n - block + 1, (draws, n // block + 1))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return tuple(np.quantile(x[idx].mean(axis=1), [0.05, 0.95]))


def summary(t: pd.DataFrame, p: Panel) -> dict:
    x = day_pnl(t, p)
    eq = (1 + x).cumprod()
    lo, hi = block_ci(x.to_numpy())
    byq = x.groupby(x.index.to_period("Q")).sum()
    win, loss = t.loc[t["net"] > 0, "net"], t.loc[t["net"] <= 0, "net"]
    bp = 1e4
    return {"trades_day": len(t) / len(x), "gross_bp": t["gross"].mean() * bp, "net_bp": t["net"].mean() * bp,
            "taker_gross_bp": t["tg0"].mean() * bp, "delay_gross_bp": t["tg1"].mean() * bp,
            "taker_net_bp": t["tg0"].mean() * bp - 16, "hit": (t["net"] > 0).mean(),
            "win_loss": float(win.mean() / -loss.mean()), "worst_bp": t["net"].min() * bp,
            "day_mean_pct": x.mean() * 100, "ci_lo": lo * 100, "ci_hi": hi * 100, "sr_day": x.mean() / x.std(),
            "maxdd_pct": (1 - eq / eq.cummax()).max() * 100, "q_pos": int((byq > 0).sum()), "q": len(byq),
            "by_q_pct": {str(k): round(v * 100, 2) for k, v in byq.items()}}


def random_book(t: pd.DataFrame, p: Panel, draws: int = 10) -> float:
    """Mean day P&L (%) of random coins and sides at the arm's own times."""
    out = []
    for s in range(draws):
        rng = np.random.default_rng(s)
        d = t[["r", "i", "time"]].assign(j=rng.integers(0, len(D.COINS), len(t)), side=rng.choice([-1, 1], len(t)))
        d["sigma"] = p.sigma[d["r"], d["j"]]
        d = outcome(p, d.reset_index(drop=True), X.Exec())
        out.append(day_pnl(d[d["filled"]], p).mean() * 100)
    return float(np.mean(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--h", choices=list(D.HORIZONS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--shuffle", action="store_true", help="the SHUFFLE check: only A, on labels shuffled in the hour")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = Panel(a.raw, a.h, a.holdout)
    score = train_a(p, a.seed, a.shuffle)
    if a.shuffle:
        print(a.h, "shuffled rank IC", np.nanmean(rank_ic(score, p.y)[np.asarray(p.q >= FIRST_TEST)]))
        return
    tag = f"{a.h}_s{a.seed}" + ("_holdout" if a.holdout else "")
    np.save(out / f"score_{tag}.npy", score)
    dev = np.asarray(p.q >= FIRST_TEST)
    res = {"ic": {n: float(np.nanmean(rank_ic(s, p.y)[dev])) for n, s in {"A": score, **p.rules()}.items()}}
    cand = candidates(p, score, X.Exec())
    books = {"A": book(as_folds(cand)), "A+C": book(judge(p, cand, a.seed))}
    for n, s in p.rules().items():
        s = np.where(np.isfinite(score), s, np.nan)
        books[n] = book(as_folds(candidates(p, s, X.Exec())))
    for n, t in books.items():
        t.drop(columns=["q"]).to_parquet(out / f"trades_{tag}_{n}.parquet")
        res[n] = summary(t, p)
    for n in ("A", "A+C"):
        res[n]["random_day_pct"] = random_book(books[n], p)
    (out / f"res_{tag}.json").write_text(json.dumps(res, indent=1))
    print(a.h, json.dumps(res["ic"]))
    print(pd.DataFrame({k: v for k, v in res.items() if k != "ic"}).drop(index="by_q_pct").to_string())


if __name__ == "__main__":
    main()
