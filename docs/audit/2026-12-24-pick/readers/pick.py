"""Round PICK (../PREREGISTERED.md): ``python pick.py ROOT SCORES.npz CACHE`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "2026-12-24-entry-filters" / "readers"))
import entry_filters as E  # noqa: E402

T, Z, W, B, X = E.T, E.Z, E.W, E.B, E.X
EXITS = [("none", 0.0), *(("target", k) for k in T.LEVELS), *(("stop", k) for k in T.LEVELS)]
PLAIN, PICK = ("-", "-", "none", 0.0), ("SHORTS", "-", "target", 3.0)
H = X.HOLD


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    sig, spread = W.load_scores(sys.argv[2], uni)
    risk = pd.read_pickle(sys.argv[3])["risk"]["up"]
    c4, a = T.candles(sys.argv[1], uni.index, uni.columns), T.atr(m)
    s = E.signals(m, c4)
    px, f = m["px"].to_numpy(), m["fund"].to_numpy()
    four = (uni.index >= W.SPANS["four years"].start) & (uni.index <= X.HOLDOUT - pd.Timedelta(days=H + 1))
    days = uni.index[four]

    def grid(raw: pd.DataFrame, only: tuple = (), **own) -> tuple[pd.DataFrame, dict]:
        d, j = np.nonzero((raw.to_numpy() != 0) * four[:, None] * np.isfinite(px) * np.isfinite(a))
        q, e = np.sign(raw.to_numpy()[d, j]), px[d, j]
        path = {k: v[6 * d[:, None] + np.arange(T.BARS), j[:, None]] for k, v in c4.items()}
        seen = pd.DataFrame(path["c"]).ffill(axis=1).to_numpy()
        mark = np.stack([px[d + i, j] for i in range(1, H + 1)], 1)  # a coin that stops trading: its last close
        mark = np.where(np.isfinite(mark), mark, seen[:, 5::6])
        mark = np.where(np.isfinite(mark), mark, e[:, None])
        fund, step = np.stack([f[d + i, j] for i in range(H)], 1), np.arange(H)
        w = {"-": raw.to_numpy(), "SHORTS": Z.filtered(raw, risk)[0].to_numpy()}
        wt = {}
        for r, v in w.items():
            wt[r, "-"] = v
            wt |= {(r, k): E.rebuild(v, keep, k != "MARKET") for k, keep in E.keep(v, s, **own).items()}
        out = {}
        for kind, k in EXITS:
            price, at = (mark[:, -1], np.full(len(d), T.BARS)) if kind == "none" else T.leave(
                path, e, q, k * a[d, j], mark[:, -1], kind == "stop")
            last = np.minimum(at // 6, H - 1)[:, None]
            p = np.where(step < last, mark, price[:, None])
            r = q[:, None] * (np.diff(np.c_[e, p], axis=1) / e[:, None] - np.where(step <= last, fund, 0))
            r = r - W.FEE / 2 * ((step == 0) + (step == last).astype(float))
            at_day = (d[:, None] + step).ravel()
            for (x, y), v in wt.items():
                if not only or (x, y, kind, k) in only:
                    out[x, y, kind, k] = 100 * np.bincount(at_day, (np.abs(v[d, j])[:, None] / H * r).ravel(), len(four))[four]
        return pd.DataFrame(out, days), wt

    def walk(g: pd.DataFrame, best: int) -> tuple[pd.Series, list]:
        got, names = [], []
        for q in pd.period_range("2023Q3", "2026Q2", freq="Q"):
            old = g[g.index < q.start_time - pd.Timedelta(days=1)]
            top = (old.mean() / old.std()).nlargest(best).index
            got.append(g.loc[(g.index >= q.start_time) & (g.index <= q.end_time), top].mean(axis=1))
            names.append((str(q), " ".join(str(v) for v in top[0] if v not in ("-", "none", 0.0)) or "plain"))
        return pd.concat(got), names

    def line(name: str, x: pd.Series, gross: str = "") -> None:
        eq = (1 + x / 100).cumprod()
        lo, hi = T.ci(x.to_numpy(), 0.05)
        h = [x[x.index < "2024-07-01"].mean(), x[x.index >= "2024-07-01"].mean()]
        print(f"{name:34s} {x.mean():+.4f} % a day [{lo:+.4f}, {hi:+.4f}] halves {h[0]:+.3f} {h[1]:+.3f}  a year {365 * x.mean():+5.1f} %  "
              f"Sharpe {x.mean() / x.std() * 365 ** 0.5:.2f}  largest fall {100 * (1 - eq / eq.cummax()).max():.1f} %  worst day {x.min():+.2f} %{gross}")

    def less(name: str, x: pd.Series, y: pd.Series) -> float:
        lo, hi = T.ci((x - y).to_numpy(), 0.05)
        print(f"{name:34s} {(x - y).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]" + (
            " -> " + ("CHOOSING PAYS" if lo > 0 else "CHOOSING HURTS" if hi < 0 else "NOT SHOWN") if name.startswith("WALK less") else ""))

    g, wt = grid(B.weights(sig["MASTER"], m, uni, hold=1), spread=spread["MASTER"].to_numpy(), other=sig["OWNMSE"].to_numpy())
    plain, pick = g[PLAIN], g[PICK]
    print(len(g.columns), "books\n\n1. WALK, 2023Q3 .. 2026Q2")
    one, names = walk(g, 1)
    ten, _ = walk(g, 10)
    base = plain.loc[one.index]
    for n, x in (("plain", base), ("WALK, the best of the past", one), ("the ten best of the past", ten), ("PICK on the same days", pick.loc[one.index])):
        line(n, x)
    top = g.loc[one.index].mean().idxmax()
    line("best in hindsight " + " ".join(map(str, top)), g.loc[one.index, top])
    less("WALK less plain", one, base)
    less("ten best less plain", ten, base)
    print("  chosen:", "; ".join(f"{a} {b}" for a, b in names))

    print("\n2. and 3. PICK and SIZE, four years")
    size = (plain.rolling(60).std() / pick.rolling(60).std()).shift(2).fillna(1.0).clip(upper=2.0)
    gross = pd.Series(np.abs(wt["SHORTS", "-"]).sum(1), uni.index).rolling(H, min_periods=1).mean()[four]
    for n, x, k in (("plain", plain, 1.0), ("SHORTS", g["SHORTS", "-", "none", 0.0], 1.0), ("PICK", pick, 1.0),
                    ("SIZE, PICK at the plain risk", pick * size, size), ("PICK x 1.5", 1.5 * pick, 1.5), ("PICK x 2", 2 * pick, 2.0)):
        line(n, x, f"  gross mean {(gross * k).mean():.2f} max {(gross * k).max():.2f}")
    less("PICK less plain", pick, plain)
    less("SIZE less plain", pick * size, plain)

    rng, w5, p5, b5 = np.random.default_rng(0), 0, 0, 0
    for _ in range(5):
        r = B.weights(pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni), m, uni, hold=1)
        h, _ = grid(r)
        w5, p5, b5 = w5 + walk(h, 1)[0] / 5, p5 + h[PICK] / 5, b5 + h[PLAIN] / 5
    print("\n4. mean of five RANDOM books")
    line("plain", b5)
    line("PICK", p5)
    line("WALK", w5)
    less("PICK less plain", p5, b5)
    less("WALK less plain, RANDOM", w5, b5.loc[w5.index])


if __name__ == "__main__":
    main()
