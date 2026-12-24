"""Round TAKEPROFIT, part 2 (../PREREGISTERED.md): ``python filtered.py ROOT SCORES.npz CACHE`` from the repository root
(CACHE is written by whenfails.py and holds the walk-forward risk)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import take_profit as T  # noqa: E402
import xs_short as Z  # noqa: E402

W, B, X = T.W, T.B, T.X
EXITS = [("none", np.nan), *(("target", k) for k in T.LEVELS), *(("stop", k) for k in T.LEVELS)]


def books(raw: pd.DataFrame, risk: dict) -> dict[str, np.ndarray]:
    s = Z.filtered(raw, risk["up"])[0]
    return {"no filter": raw.to_numpy(), "SHORTS": s.to_numpy(), "BOTH": -Z.filtered(-s, risk["down"])[0].to_numpy()}


def line(x: np.ndarray, p: float = 0.05) -> str:
    lo, hi = T.ci(x, p)
    return f"{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    risk = pd.read_pickle(sys.argv[3])["risk"]
    c4, a = T.candles(sys.argv[1], uni.index, uni.columns), T.atr(m)
    px, f = m["px"].to_numpy(), m["fund"].to_numpy()
    four = (uni.index >= W.SPANS["four years"].start) & (uni.index <= X.HOLDOUT - pd.Timedelta(days=X.HOLD + 1))
    late = (uni.index >= W.SPANS["2024-26"].start)[four]
    rng = np.random.default_rng(0)

    def run(sig: pd.DataFrame, exits: list, show: bool) -> dict:
        raw = B.weights(sig, m, uni, hold=1)
        bk = books(raw, risk)
        d, j = np.nonzero((raw.to_numpy() != 0) * four[:, None] * np.isfinite(px) * np.isfinite(a))
        q, e = np.sign(raw.to_numpy()[d, j]), px[d, j]
        path = {k: v[6 * d[:, None] + np.arange(T.BARS), j[:, None]] for k, v in c4.items()}
        end, seen = px[d + X.HOLD, j], pd.DataFrame(path["c"]).ffill(axis=1).to_numpy()[:, -1]
        end = np.where(np.isfinite(end), end, np.where(np.isfinite(seen), seen, e))
        fund = np.cumsum(np.stack([f[d + i, j] for i in range(X.HOLD)], 1), 1)
        out = {}
        for kind, k in exits:
            price, at = (end, np.full(len(d), T.BARS)) if kind == "none" else T.leave(
                path, e, q, k * a[d, j], end, kind == "stop")
            n = T.net_of(q, e, price, at, fund)
            for name, w in bk.items():
                v = w[d, j]
                x = 100 * np.bincount(d, np.abs(v) / X.HOLD * n, len(four))[four]
                out[name, kind, k] = x
                if show:
                    g, eq = v != 0, (1 + x / 100).cumprod()
                    o = np.sort(n[g])[:g.sum() // 100]
                    base = out[name, "none", EXITS[0][1]]
                    dif, t = x - base, ""
                    if kind != "none":
                        lo, hi = T.ci(dif, 0.01)
                        by = dif[~late].mean(), dif[late].mean()
                        t = (f"  less none {dif.mean():+.4f} CI99 [{lo:+.4f}, {hi:+.4f}] halves {by[0]:+.3f} {by[1]:+.3f} "
                             + ("HELPS" if lo > 0 and min(by) > 0 else "HURTS" if hi < 0 else "-"))
                    print(f"{name:10s}{kind:7s}{'' if kind == 'none' else k:>4} trades {g.sum():6d} hit {100 * (n[g] > 0).mean():4.1f} %"
                          f"  a trade {100 * n[g].mean():+.3f} (short {100 * n[g & (q < 0)].mean():+.3f})  worst 1 % {100 * o.mean():+.0f}"
                          f"  book {line(x)} by half {x[~late].mean():+.3f} {x[late].mean():+.3f}  max fall "
                          f"{100 * (1 - eq / np.maximum.accumulate(eq)).max():.1f} %{t}")
        return out

    print("MASTER, the traded tenth a side; book in % of capital a day, CI95")
    sig = W.load_scores(sys.argv[2], uni)[0]["MASTER"]
    got = run(sig, EXITS, True)
    key = ("none", EXITS[0][1])
    three = ("target", 3.0)
    ran = [run(pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni), [EXITS[0], three], False)
           for _ in range(10)]
    ran = {k: sum(r[k] for r in ran) / 10 for k in ran[0]}
    print("\nfilter less no filter, held to the end; and with the 3 ATR target")
    for n, o in (("MASTER", got), ("RANDOM x 10", ran)):
        for flt in ("SHORTS", "BOTH"):
            print(f"  {n:12s}{flt:7s} {line(o[flt, *key] - o['no filter', *key])}   3 ATR: "
                  f"{line(o[flt, *three] - o['no filter', *three])}")
        print(f"  {n:12s} books held to the end: " + ", ".join(f"{k} {o[k, *key].mean():+.4f}" for k in ("no filter", "SHORTS", "BOTH"))
              + f"; SHORTS with 3 ATR {o['SHORTS', *three].mean():+.4f}, less no filter and no target "
              + line(o["SHORTS", *three] - o["no filter", *key]))


if __name__ == "__main__":
    main()
