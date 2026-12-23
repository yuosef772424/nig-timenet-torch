"""SIGMACHECK (PREREGISTERED.md in this folder). Usage (Colab): python sigma_check.py ARTIFACT RUNS_ROOT OUT_JSON
RUNS_ROOT holds P, P34, C, C34 (flip_decomp.py outputs). Per fold 0-2: the seed-mean sigma (close: sqrt(epistemic^2 +
aleatoric^2)) and mu of P and C on TEST, past-only traditional volatility predictors from each coin's bar series, the
within-time rank ICs (next abs return, next range, next return), the partial IC of sigma beyond the traditional ones,
and per-time books (mu quintile long-short with equal / 1/sigma / 1/NATR weights; the low-vol book by sigma and by
NATR) at holds of 1, 6, 24 bars, net of 0.08 % a side."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import LAST_COLUMNS, TS_COL
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.data_io.loading import LoaderSettings, load_dataset
from nig_timenet_torch.stats import metrics

COST = 0.0008
HOLDS = (1, 6, 24)
L = {c: i for i, c in enumerate(LAST_COLUMNS)}


def bars(artifact: str) -> pd.DataFrame:
    """One row per (coin, bar): close, high, low, NATR_14 at the bar, and the past-only predictors."""
    ds = load_dataset(LoaderSettings(name=artifact, local_dir="")).dataset
    lc = np.asarray(ds["last_candles"])
    fo = list(ds["feature_order"])
    natr = np.asarray(ds["X_4h"][:, -1, fo.index("NATR_14")], dtype=np.float64)
    df = pd.DataFrame({"ts": lc[:, TS_COL].astype("int64"), "coin": row_coins(ds, np.arange(len(lc))).astype(str),
                       "close": lc[:, L["last_close"]], "high": lc[:, L["last_high"]], "low": lc[:, L["last_low"]],
                       "natr": natr}).sort_values(["coin", "ts"]).reset_index(drop=True)
    bar = pd.Timedelta(ds["base_tf"]).value
    g = df.groupby("coin", sort=False)
    contiguous = g["ts"].diff().eq(bar)
    r = (df["close"] / g["close"].shift(1) - 1.0).where(contiguous)
    df["last_abs"] = r.abs()
    df["last_range"] = (df["high"] - df["low"]) / df["close"]
    df["mean_abs6"] = r.abs().groupby(df["coin"]).transform(lambda s: s.rolling(6, min_periods=6).mean())
    df["mean_abs24"] = r.abs().groupby(df["coin"]).transform(lambda s: s.rolling(24, min_periods=24).mean())
    df["sd24"] = r.groupby(df["coin"]).transform(lambda s: s.rolling(24, min_periods=24).std())
    for h in HOLDS:     # the future h-bar return and (h = 1) range, only when the bars are contiguous
        fut = g["close"].shift(-h)
        ok = (g["ts"].shift(-h) - df["ts"]).eq(h * bar)
        df[f"fwd{h}"] = (fut / df["close"] - 1.0).where(ok)
    nh, nl = g["high"].shift(-1), g["low"].shift(-1)
    df["next_range"] = ((nh - nl) / df["close"]).where((g["ts"].shift(-1) - df["ts"]).eq(bar))
    return df.set_index(["ts", "coin"])


def signals(root: Path, arm_dirs: list[str], fold: int) -> pd.DataFrame:
    parts = []
    for d in arm_dirs:
        for p in sorted((root / d).glob(f"fold_{fold:03d}_seed_*/test_table.parquet")):
            t = pd.read_parquet(p, columns=["timestamp", "asset", "y_close", "y_close_epistemic", "y_close_aleatoric"])
            parts.append(pd.DataFrame({"ts": pd.DatetimeIndex(t["timestamp"]).asi8, "coin": t["asset"].astype(str),
                                       "mu": t["y_close"].to_numpy(),
                                       "sigma": np.hypot(t["y_close_epistemic"], t["y_close_aleatoric"]).to_numpy()}))
    s = pd.concat(parts).groupby(["ts", "coin"]).mean()
    s.attrs["n_seeds"] = len(parts)
    return s


def xs_rank(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby(level="ts")[col].rank(pct=True)


def partial_ic(df: pd.DataFrame, target: str, x: str, controls: list[str]) -> dict:
    """Within-time rank OLS: rank(target) on rank(x) + rank(controls), all demeaned per time; the x coefficient's
    share of explained variance and the IC of x's residual (x rank orthogonal to the controls) with the target."""
    cols = [target, x, *controls]
    d = df[cols].dropna()
    R = pd.DataFrame({c: xs_rank(d, c) for c in cols})
    R = R - R.groupby(level="ts").transform("mean")
    Z = R[controls].to_numpy()
    beta, *_ = np.linalg.lstsq(Z, R[x].to_numpy(), rcond=None)
    resid = R[x].to_numpy() - Z @ beta
    r2_x_on_controls = 1.0 - resid.var() / R[x].to_numpy().var()
    ts = d.index.get_level_values("ts").to_numpy()
    return {"ic_resid": float(metrics.rank_ic(d[target].to_numpy(), resid, ts)),
            "r2_sigma_from_traditional": float(r2_x_on_controls)}


def book(df: pd.DataFrame, h: int, score: str, weight: str | None, low_minus_high: bool = False) -> dict:
    """Quintile long-short per time on ``score`` (top minus bottom; ``low_minus_high``: bottom minus top), legs
    weighted by 1 / ``weight`` (None: equal), each leg's weights summing to 1; rebalanced every h bars; net of 4
    sides."""
    cols = [score, f"fwd{h}"] + ([weight] if weight else [])
    groups = dict(tuple(df[cols].groupby(level="ts")))
    times = np.sort(np.fromiter(groups, dtype=np.int64))
    pnl = []
    for t in times[::max(1, h)]:   # the TEST times are consecutive 4 h bars: every h-th one, non-overlapping holds
        d = groups[t].dropna()
        if len(d) < 20:
            continue
        q = d[score].rank(pct=True)
        top, bot = d[q > 0.8], d[q <= 0.2]
        if low_minus_high:
            top, bot = bot, top

        def leg(x):
            w = np.ones(len(x)) if weight is None else 1.0 / np.maximum(x[weight].to_numpy(), 1e-12)
            return float((w / w.sum()) @ x[f"fwd{h}"].to_numpy())
        pnl.append(leg(top) - leg(bot) - 4 * COST)
    p = np.asarray(pnl)
    return {"n": int(len(p)), "mean_pct": float(p.mean() * 100), "sharpe": float(p.mean() / p.std(ddof=1)),
            "pos_share": float((p > 0).mean())} if len(p) > 2 else {"n": int(len(p))}


def main() -> None:
    art, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    B = bars(art)
    trad = ["last_abs", "last_range", "mean_abs6", "mean_abs24", "sd24", "natr"]
    res = {}
    for fold in (0, 1, 2):
        sP, sC = signals(root, ["P", "P34"], fold), signals(root, ["C", "C34"], fold)
        df = B.join(sP.rename(columns={"mu": "mu_P", "sigma": "sigma"}), how="inner").join(
            sC[["mu"]].rename(columns={"mu": "mu_C"}), how="inner")
        df["har"] = (xs_rank(df, "last_abs") + xs_rank(df, "mean_abs6") + xs_rank(df, "mean_abs24")) / 3
        df["next_abs"] = df["fwd1"].abs()
        ts = df.index.get_level_values("ts").to_numpy()
        ic = {}
        for target in ("next_abs", "next_range"):
            ic[target] = {c: float(metrics.rank_ic(df[target].to_numpy(), df[c].to_numpy(), ts))
                          for c in ["sigma", *trad, "har"]}
        ic["fwd1_neg"] = {c: float(metrics.rank_ic(df["fwd1"].to_numpy(), -df[c].to_numpy(), ts))
                          for c in ["sigma", "natr", "sd24", "har"]}
        ic["mu_C_fwd1"] = float(metrics.rank_ic(df["fwd1"].to_numpy(), df["mu_C"].to_numpy(), ts))
        ic["sigma_vs_last_abs"] = float(metrics.rank_ic(df["last_abs"].to_numpy(), df["sigma"].to_numpy(), ts))
        part = {t: partial_ic(df, t, "sigma", ["last_abs", "last_range", "mean_abs6", "mean_abs24", "sd24", "natr"])
                for t in ("next_abs", "next_range")}
        books = {}
        for h in HOLDS:
            books[f"h{h}"] = {
                "mu_equal": book(df, h, "mu_C", None), "mu_inv_sigma": book(df, h, "mu_C", "sigma"),
                "mu_inv_natr": book(df, h, "mu_C", "natr"),
                "lowvol_sigma": book(df, h, "sigma", None, low_minus_high=True),
                "lowvol_natr": book(df, h, "natr", None, low_minus_high=True)}
        res[f"fold{fold}"] = {"rows": int(len(df)), "seeds_P": sP.attrs["n_seeds"], "seeds_C": sC.attrs["n_seeds"],
                              "ic": ic, "partial": part, "books": books}
        print(json.dumps({f"fold{fold}": res[f"fold{fold}"]}, default=float), flush=True)
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
