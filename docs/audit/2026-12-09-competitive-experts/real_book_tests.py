"""Round 9: the entry / exit book test on the tables of a finished rolling run. Usage:
python real_book_tests.py OUT_JSONL LABEL OUT_DIR [OUT_DIR ...]   (every OUT_DIR holds fold_000_seed_*/)
The model's rules: one candle (4 h); entry at the signal bar's close, exit one bar later (y_ret); side and strength from the
class output p_dir. Rule books: same shape, direction (momentum / reversal) chosen on VAL, applied to TEST."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COSTS = {"gross": 0.0, "maker_0.02": 0.0002, "project_0.08": 0.0008}     # per side
SHARES = (0.2, 1.0, 0.05)
RULES = ("ret_1bar", "ret_1d", "ret_5d", "asym")


def load(d: Path, stage: str) -> pd.DataFrame:
    p = pd.read_parquet(d / f"panel_frame_{stage}.parquet")
    b = pd.read_parquet(d / f"battery_table_{stage}.parquet")
    assert (p["p_dir"].to_numpy() == b["p_dir"].to_numpy()).all() and (p["coin"].to_numpy() == b["coin"].to_numpy()).all()
    df = p[["time", "coin", "p_dir", "y_ret", "ret_1d", "asym"]].copy()
    df["last_close"] = b["last_close"].to_numpy()
    df = df.sort_values(["coin", "time"]).reset_index(drop=True)
    g = df.groupby("coin")["last_close"]
    df["ret_1bar"] = g.pct_change(1)
    df["ret_5d"] = g.pct_change(30)
    return df.sort_values(["time", "coin"]).reset_index(drop=True)


def select(df: pd.DataFrame, strength: np.ndarray, share: float) -> np.ndarray:
    """Boolean mask: per timestamp the strongest ``share`` of the rows that have a finite strength."""
    s = pd.Series(strength, index=df.index)
    rank = s.groupby(df["time"]).rank(pct=True, method="first", ascending=True)
    return (rank >= 1.0 - share + 1e-12).to_numpy() & np.isfinite(strength)


def book(df, side, strength, share):
    m = select(df, strength, share)
    t = df.loc[m, ["time"]].copy()
    t["gross"] = (side * df["y_ret"].to_numpy())[m]
    t["day"] = t["time"].dt.floor("D")
    return t


def boot_ci(day_vals: np.ndarray, block: int = 5, n: int = 1000, seed: int = 0, level: float = 0.90):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(day_vals) / block))
    starts = np.arange(0, len(day_vals) - block + 1)
    means = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, nb)])[:len(day_vals)]
        means.append(day_vals[idx].mean())
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarize(t: pd.DataFrame, cost: float) -> dict:
    net = t["gross"] - 2 * cost
    day = net.groupby(t["day"]).sum()
    lo, hi = boot_ci(day.to_numpy())
    tr_lo, tr_hi = boot_ci(net.groupby(t["day"]).mean().to_numpy())
    return {"n_trades": int(len(t)), "net_per_trade_pct": float(net.mean() * 100),
            "net_per_trade_ci90_pct": [tr_lo * 100, tr_hi * 100],
            "mean_day_pct": float(day.mean() * 100), "mean_day_ci90_pct": [lo * 100, hi * 100],
            "winning_days": float((day > 0).mean()), "days": int(len(day))}


def rule_signals(df: pd.DataFrame) -> dict:
    return {r: df[r].to_numpy(np.float64) for r in RULES}


def one(out_dir: Path, seed: int) -> dict:
    d = out_dir / f"fold_000_seed_{seed}"
    val, test = load(d, "val"), load(d, "test")
    rec = {"seed": seed, "books": {}}
    p = test["p_dir"].to_numpy()
    model_side, model_str = np.where(p > 0.5, 1.0, -1.0), np.abs(p - 0.5)
    y = test["y_ret"].to_numpy()
    rec["hit_rate_all"] = float((np.sign(y) == model_side).mean())
    # direction of every rule: momentum (+1) or reversal (-1), by the sign of the VAL gross mean of the share-0.2 book
    dirs = {}
    for r, f in rule_signals(val).items():
        gv = book(val, np.sign(f), np.abs(f), 0.2)["gross"].mean()
        dirs[r] = 1.0 if gv >= 0 else -1.0
    rec["rule_direction_from_val"] = dirs
    rng = np.random.default_rng(seed)
    for share in SHARES:
        row = {}
        tm = book(test, model_side, model_str, share)
        row["model"] = {c: summarize(tm, v) for c, v in COSTS.items()}
        rnd = []
        for _ in range(30):               # placebo: the model's strengths, random sides
            rnd.append(book(test, rng.choice([-1.0, 1.0], len(test)), model_str, share)["gross"].mean() * 100)
        row["model_random_side_gross_per_trade_pct"] = float(np.mean(rnd))
        daily = {"model": tm.groupby("day")["gross"].sum()}
        for r, f in rule_signals(test).items():
            tr = book(test, dirs[r] * np.sign(f), np.abs(f), share)
            row[r] = {c: summarize(tr, v) for c, v in COSTS.items()}
            daily[r] = tr.groupby("day")["gross"].sum()
        row["always_long_all_rows"] = {c: summarize(book(test, np.ones(len(test)), np.ones(len(test)), 1.0), v)
                                       for c, v in COSTS.items()}
        D = pd.DataFrame(daily).fillna(0.0)
        X, yv = D[list(RULES)].to_numpy(), D["model"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)         # no intercept: what the rules' daily books take of it
        resid = yv - X @ beta
        c1 = np.column_stack([np.ones(len(X)), X])
        r1 = yv - c1 @ np.linalg.lstsq(c1, yv, rcond=None)[0]
        row["residual"] = {"model_mean_day_gross_pct": float(yv.mean() * 100),
                           "residual_mean_day_gross_pct": float(resid.mean() * 100),
                           "residual_share_of_model": float(resid.mean() / yv.mean()) if yv.mean() != 0 else None,
                           "r2_with_intercept": float(1 - r1.var() / yv.var()), "betas": dict(zip(RULES, map(float, beta)))}
        rec[f"share_{share}"] = row
    rec["spearman_signal_vs_feature"] = {
        r: float(spearmanr(p - 0.5, test[r], nan_policy="omit")[0]) for r in RULES}
    return rec


def main() -> None:
    out_jsonl, label = sys.argv[1], sys.argv[2]
    for od in sys.argv[3:]:
        for seed in (0, 1):
            rec = {"label": label if len(sys.argv) == 4 else Path(od).parent.name, **one(Path(od), seed)}
            with open(out_jsonl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(rec["label"], seed, "done", flush=True)


if __name__ == "__main__":
    main()
