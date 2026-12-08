"""Where is an edge net of cost? R6 TEST frames: holding k bars, top-q selection, model-level TP / SL (no training)."""
import numpy as np
import pandas as pd

from nig_timenet_torch.eval.day_metrics import orient
from nig_timenet_torch.stats import metrics

RT = 0.0016
R = "/content/drive/MyDrive/nig_timenet_runs"


def fwd(f, k):
    """k-bar forward return from the chain of y_ret (NaN when the next k rows of the coin are not consecutive 4 h)."""
    out = np.full(len(f), np.nan)
    for _, g in f.groupby("coin"):
        g = g.sort_values("time")
        t = g["time"].to_numpy().astype("datetime64[h]").astype(np.int64)
        lr = np.log1p(g["y_ret"].to_numpy())
        cs = np.concatenate([[0], np.cumsum(lr)])
        n = len(g)
        v = np.full(n, np.nan)
        for i in range(n - k + 1):
            if t[i + k - 1] - t[i] == 4 * (k - 1):
                v[i] = np.expm1(cs[i + k] - cs[i])
        out[g.index.to_numpy()] = v
    return out


def book(score, ret, q):
    """long / short the top q share of rows by |score| (sign of score), one trade per row, net of a round trip."""
    s = np.asarray(score, float)
    ok = np.isfinite(ret) & np.isfinite(s)
    th = np.quantile(np.abs(s[ok]), 1 - q)
    sel = ok & (np.abs(s) >= th)
    pnl = np.sign(s[sel]) * ret[sel] - RT
    win, loss = pnl[pnl > 0], pnl[pnl <= 0]
    return (f"n {sel.sum():5d} net/trade {pnl.mean() * 100:+.3f}% hit {np.mean(pnl > 0):.3f} "
            f"win/loss {win.mean() / -loss.mean():.2f} long share {np.mean(s[sel] > 0):.2f}")


if __name__ == "__main__":
    for arm, seeds in (("r6", (0, 1)), ("r5", (0,))):
        for seed in seeds:
            d = f"{R}/modular-rolling-{arm}-001/out/fold_000_seed_{seed}"
            f = pd.read_parquet(f"{d}/panel_frame_test.parquet").reset_index(drop=True)
            v = pd.read_parquet(f"{d}/panel_frame_val.parquet")
            ts = f["time"].to_numpy().astype(np.int64)
            asym = orient(v, v["asym"].to_numpy()) * f["asym"].to_numpy()
            scores = {"mu": f["mu"].to_numpy(), "mu/sd": (f["mu"] / f["sigma"]).to_numpy(), "asym": asym,
                      "hi+lo": (f["pred_high"] + f["pred_low"]).to_numpy()}
            print(f"=== {arm} seed {seed}")
            for k in (1, 2, 3, 6):
                rk = fwd(f, k)
                print(f" k={k} bars ({4 * k} h): mean |r| {np.nanmean(np.abs(rk)) * 100:.2f}%")
                for name, s in scores.items():
                    ok = np.isfinite(rk)
                    ic = metrics.rank_ic(rk[ok], s[ok], ts[ok])
                    # market-relative: demean the return inside the timestamp
                    print(f"   {name:6s} IC {ic:+.4f} | top 5% {book(s, rk, 0.05)} | top 1% {book(s, rk, 0.01)}")
            # one bar, model levels: long when mu > 0 with TP at pred_high, SL at pred_low (short mirrored); stop first
            y, fh, fl = f["y_ret"].to_numpy(), f["fut_high"].to_numpy(), f["fut_low"].to_numpy()
            ph, pl = f["pred_high"].to_numpy(), f["pred_low"].to_numpy()
            for name, s in scores.items():
                long = s > 0
                tp = np.where(long, ph, -pl)
                sl = np.where(long, -pl, ph)
                up, dn = np.where(long, fh, -fl), np.where(long, -fl, fh)    # favourable / adverse extremes
                r = np.where(long, y, -y)
                valid = (tp > 0) & (sl > 0)
                pnl = np.where(dn >= sl, -sl, np.where(up >= tp, tp, r)) - RT
                for q in (1.0, 0.2, 0.05):
                    th = np.quantile(np.abs(s[valid]), 1 - q)
                    sel = valid & (np.abs(s) >= th)
                    p = pnl[sel]
                    print(f"  TP/SL model levels {name:6s} top {q:4.0%}: n {sel.sum():5d} "
                          f"net/trade {p.mean() * 100:+.3f}% "
                          f"hit {np.mean(p > 0):.3f} win/loss {p[p > 0].mean() / -p[p <= 0].mean():.2f}")
