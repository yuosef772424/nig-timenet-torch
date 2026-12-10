"""Round 12: is the fold-0 LONG top5% |mu| book skill or the market's drift? Usage:
python real_long_book_test.py OUT_DIR OUT_JSONL [--cap K] [--honest]     (OUT_DIR holds fold_000_seed_{0,1}/ of the run the grid came from)
Pre-registered in PREREGISTERED.md, "Round 12" (rule verbatim there). CPU only, reads the saved TEST / VAL tables."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MAKER, TAKER = 0.0002, 0.0008          # per side
N_DRAWS, BLOCK, N_BOOT = 200, 5, 1000


def load(d: Path, stage: str) -> pd.DataFrame:
    b = pd.read_parquet(d / f"battery_table_{stage}.parquet")
    p = pd.read_parquet(d / f"panel_frame_{stage}.parquet")
    assert (b["p_dir"].to_numpy() == p["p_dir"].to_numpy()).all() and (b["coin"].to_numpy() == p["coin"].to_numpy()).all()
    df = pd.DataFrame({"time": p["time"].to_numpy(), "coin": p["coin"].to_numpy(), "mu": b["mu"].to_numpy(),
                       "p_dir": b["p_dir"].to_numpy(), "y": b["y_ret"].to_numpy(), "dir_true": b["dir_true"].to_numpy(),
                       "atr": b["atr"].to_numpy(), "asym": p["asym"].to_numpy(), "last_close": b["last_close"].to_numpy()})
    order = df.sort_values(["coin", "time"])
    df["ret1"] = order.groupby("coin")["last_close"].pct_change().reindex(df.index)
    df["rel"] = df["y"] - df.groupby("time")["y"].transform("mean")
    df["side"] = np.where(df["p_dir"] > 0.5, 1.0, -1.0)
    return df


def top_abs(values, pct, mask):
    base = np.where(mask)[0]
    k = max(1, int(len(base) * pct))
    return base[np.argsort(-np.abs(values[base]), kind="stable")[:k]]


def grid_rows(df, sign, pct=0.05):
    mask = (df["side"].to_numpy() == sign) & (df["dir_true"].to_numpy() != 0)
    return top_abs(df["mu"].to_numpy(), pct, mask)


def day_pnl(df, idx, net, P, days):
    s = pd.Series(net, index=pd.DatetimeIndex(df["time"].to_numpy()[idx]).floor("D"))
    return (s.groupby(level=0).sum() / P).reindex(days, fill_value=0.0)


def moving_blocks(n, rng):
    nb = int(math.ceil(n / BLOCK))
    starts = rng.choice(np.arange(0, n - BLOCK + 1), nb)
    return np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]


def boot_mean(v, seed=0):
    rng = np.random.default_rng(seed)
    m = [v[moving_blocks(len(v), rng)].mean() for _ in range(N_BOOT)]
    return [float(x) for x in np.quantile(m, [0.05, 0.95])]


def day_stats(v):
    v = np.asarray(v, float)
    tot = v.sum()
    srt = np.sort(v)[::-1]
    drop = int(math.ceil(0.05 * len(v)))
    return {"mean_day_pct": float(v.mean() * 100), "ci90_pct": [x * 100 for x in boot_mean(v)],
            "share_days_pos": float((v > 0).mean()), "best10_share_of_total": float(srt[:10].sum() / tot) if tot > 0 else None,
            "mean_day_without_best5pct_pct": float(srt[drop:].mean() * 100), "days": int(len(v))}


def choose_by_feature(df, counts, feat, take_high, candidates):
    """Per timestamp the counts[t] rows with the highest (or lowest) feature among the candidate rows."""
    out = []
    f = df[feat].to_numpy()
    for t, rows in candidates.items():
        n = counts.get(t, 0)
        if n == 0:
            continue
        r = rows[np.isfinite(f[rows])]
        if len(r) == 0:
            continue
        order = np.argsort(-f[r] if take_high else f[r], kind="stable")
        out.append(r[order[:n]])
    return np.concatenate(out) if out else np.array([], int)


def cap_per_bar(df, idx, k):
    """Round 13: keep at each bar the k rows of idx with the largest |mu|."""
    t = pd.Series(df["time"].to_numpy()[idx])
    mu = np.abs(df["mu"].to_numpy()[idx])
    order = pd.DataFrame({"t": t.to_numpy(), "mu": -mu, "i": idx}).sort_values(["t", "mu"], kind="stable")
    return order.groupby("t").head(k)["i"].to_numpy()


def one(out_dir: Path, seed: int, cap=None, honest=False) -> dict:
    d = out_dir / f"fold_000_seed_{seed}"
    test, val = load(d, "test"), load(d, "val")
    rec = {"seed": seed, "cap": cap, "honest": honest}
    if honest:
        idx = top_abs(test["mu"].to_numpy(), 0.05, test["side"].to_numpy() == 1.0)
    else:
        idx = grid_rows(test, +1.0)
    if cap:
        idx = cap_per_bar(test, idx, cap)
    y, rel = test["y"].to_numpy(), test["rel"].to_numpy()
    g08 = (y[idx] - 2 * TAKER)
    rec["check0"] = {"n": int(len(idx)), "abs_net_per_trade_0.08_pct": float(g08.mean() * 100)}
    times = test["time"].to_numpy()
    cnt = pd.Series(times[idx]).value_counts()
    counts = {t: int(c) for t, c in cnt.items()}
    P = int(max(counts.values()))
    days = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(times).floor("D"))))
    rec["P_concurrent"] = P
    nonflat = np.ones(len(test), bool) if honest else test["dir_true"].to_numpy() != 0
    cand = {t: np.where((times == t) & nonflat)[0] for t in counts}
    # 1. the same book, relative return
    rec["relative_book"] = {"gross_per_trade_pct": float(rel[idx].mean() * 100),
                            "net_per_trade_maker_pct": float((rel[idx] - 2 * MAKER).mean() * 100),
                            "net_per_trade_0.08_pct": float((rel[idx] - 2 * TAKER).mean() * 100),
                            "absolute_gross_per_trade_pct": float(y[idx].mean() * 100), "n": int(len(idx))}
    model_net_maker = rel[idx] - 2 * MAKER
    model_day = day_pnl(test, idx, model_net_maker, P, days)
    rec["relative_day_maker"] = day_stats(model_day.to_numpy())
    rec["relative_day_maker_common_P20_mean_pct"] = float(day_pnl(test, idx, model_net_maker, 20, days).mean() * 100)
    rec["relative_day_0.08"] = day_stats(day_pnl(test, idx, rel[idx] - 2 * TAKER, P, days).to_numpy())
    # 2. placebos
    rng = np.random.default_rng(seed)
    pa, pb = [], []
    ts_list = list(counts)
    for _ in range(N_DRAWS):
        tot = 0.0
        n_tot = 0
        for t in ts_list:
            c = cand[t]
            k = min(counts[t], len(c))
            pick = rng.choice(c, k, replace=False)
            tot += (rel[pick] - 2 * MAKER).sum()
            n_tot += k
        pa.append(tot / n_tot)
        sides = rng.choice([-1.0, 1.0], len(idx))
        pb.append(float((sides * rel[idx] - 2 * MAKER).mean()))
    m = float(model_net_maker.mean())
    rec["placebo_a_random_coins"] = {"mean_net_per_trade_pct": float(np.mean(pa) * 100), "p90_pct": float(np.quantile(pa, 0.9) * 100),
                                     "share_below_model": float((np.array(pa) < m).mean())}
    rec["placebo_b_random_side"] = {"mean_net_per_trade_pct": float(np.mean(pb) * 100), "p90_pct": float(np.quantile(pb, 0.9) * 100),
                                    "share_below_model": float((np.array(pb) < m).mean())}
    rec["placebo_c_always_long_absolute"] = {"net_per_trade_maker_pct": float((y[idx] - 2 * MAKER).mean() * 100),
                                             "net_per_trade_0.08_pct": float((y[idx] - 2 * TAKER).mean() * 100)}
    # 3. rule baselines (long, same counts, relative, maker), non-flat candidates
    rules = {"reversal_last_bar": ("ret1", False), "asymmetry_momentum": ("asym", True), "high_volatility_long": ("atr", True)}
    daily = {"model": model_day.to_numpy()}
    rec["rules"] = {}
    for name, (feat, high) in rules.items():
        ridx = choose_by_feature(test, counts, feat, high, cand)
        net = rel[ridx] - 2 * MAKER
        daily[name] = day_pnl(test, ridx, net, P, days).to_numpy()
        rec["rules"][name] = {"n": int(len(ridx)), "net_per_trade_maker_pct": float(net.mean() * 100),
                              "mean_day_pct": float(daily[name].mean() * 100)}
    X = np.column_stack([np.ones(len(days))] + [daily[k] for k in rules])
    yv = daily["model"]
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    resid = yv - X @ beta
    r2 = float(1 - resid.var() / yv.var()) if yv.var() > 0 else None
    rng2 = np.random.default_rng(seed + 100)
    alphas = []
    for _ in range(N_BOOT):
        ii = moving_blocks(len(yv), rng2)
        alphas.append(np.linalg.lstsq(X[ii], yv[ii], rcond=None)[0][0])
    rec["regression"] = {"alpha_day_pct": float(beta[0] * 100), "alpha_ci90_pct": [float(x * 100) for x in np.quantile(alphas, [0.05, 0.95])],
                         "r2": r2, "betas": dict(zip(rules, map(float, beta[1:])))}
    # 5. information
    mv_val = val.groupby("time")["atr"].mean()
    e1, e2 = np.quantile(mv_val.to_numpy(), [1 / 3, 2 / 3])
    mv_test = pd.Series(times).map(test.groupby("time")["atr"].mean()).to_numpy()
    bins = np.digitize(mv_test, [e1, e2])
    rec["by_market_vol_tercile_edges_from_val"] = {
        str(b): {"n": int((bins[idx] == b).sum()), "net_per_trade_maker_pct": float((model_net_maker[bins[idx] == b]).mean() * 100)
                 if (bins[idx] == b).any() else None,
                 "all_rows_share": float((bins == b).mean())} for b in range(3)}
    sidx = grid_rows(test, -1.0)
    snet = -rel[sidx] - 2 * MAKER
    scounts = pd.Series(times[sidx]).value_counts()
    sP = int(scounts.max())
    rec["short_top5_relative"] = {"n": int(len(sidx)), "net_per_trade_maker_pct": float(snet.mean() * 100),
                                  "net_per_trade_0.08_pct": float((-rel[sidx] - 2 * TAKER).mean() * 100),
                                  "mean_day_maker_pct": float(day_pnl(test, sidx, snet, sP, days).mean() * 100)}
    # decision checks (the pre-registered rule, this seed)
    ds = rec["relative_day_maker"]
    rec["decision"] = {
        "1_net_pos_and_ci_pos": bool(ds["mean_day_pct"] > 0 and ds["ci90_pct"][0] > 0),
        "2_above_90pct_placebo_a_and_b": bool(rec["placebo_a_random_coins"]["share_below_model"] >= 0.9
                                              and rec["placebo_b_random_side"]["share_below_model"] >= 0.9),
        "3_alpha_ci_pos_and_r2_below_half": bool(rec["regression"]["alpha_ci90_pct"][0] > 0 and r2 is not None and r2 < 0.5),
        "4_best10_below_half_and_without_best5_pos": bool(ds["best10_share_of_total"] is not None and ds["best10_share_of_total"] < 0.5
                                                         and ds["mean_day_without_best5pct_pct"] > 0)}
    return rec


def main() -> None:
    out_dir, out_jsonl = Path(sys.argv[1]), sys.argv[2]
    cap = int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else None
    honest = "--honest" in sys.argv
    for seed in (0, 1):
        rec = one(out_dir, seed, cap, honest)
        with open(out_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
