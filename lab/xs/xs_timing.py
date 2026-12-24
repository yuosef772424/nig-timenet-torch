"""H8TIMING (docs/audit/2026-12-24-h8timing/PREREGISTERED.md): the 8 h forecast decides when the daily book trades.
``python lab/xs/xs_timing.py ROOT LATE.pkl KIND.pkl MASTER_RUNS LONGTRAIN_RUNS`` (forecasts of xs_h8.py --save)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402
from xs_jump import SPANS, ci95  # noqa: E402

WAIT, DRAWS = 3, 40


def timed(target: np.ndarray, score: np.ndarray, wait: int = WAIT) -> tuple[np.ndarray, float]:
    """``target``: the wanted weight at each slot; ``score``: the forecast's place in its moment, 0 to 1, NaN = none.
    Returns the weights held after each slot and the share of the wanted turnover that had to wait."""
    held, now, age = np.zeros_like(target), np.zeros(target.shape[1]), np.zeros(target.shape[1], int)
    asked = put_off = 0.0
    for t in range(len(target)):
        gap = target[t] - now
        against = ((gap > 0) & (score[t] < 0.5)) | ((gap < 0) & (score[t] > 0.5))
        stay = against & (age < wait)
        fresh = age == 0
        asked += np.abs(gap[fresh]).sum()
        put_off += np.abs(gap[fresh & stay]).sum()
        age = np.where(stay, age + 1, 0)
        now = np.where(stay, now, target[t])
        held[t] = now
    return held, put_off / max(asked, 1e-12)


def place(f: pd.DataFrame, uni: pd.DataFrame) -> np.ndarray:
    return f.where(uni).rank(axis=1, pct=True).to_numpy()


def shuffle(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = score.copy()
    for t in range(len(out)):
        k = np.flatnonzero(np.isfinite(out[t]))
        out[t, k] = out[t, rng.permutation(k)]
    return out


def main() -> None:
    root = sys.argv[1]
    m = X.load(root)
    uni = X.universe(m)
    books = {"MASTER": E.mean_rank(E.seeds(Path(sys.argv[4]), uni)),
             "LONGTRAIN": E.mean_rank(E.seeds(Path(sys.argv[5]), uni, "direct158mse", (0, 1, 2)))}
    m4, four, seen = H.bars(root), SPANS["four years"], {}
    for form, path in (("late", sys.argv[2]), ("kind", sys.argv[3])):
        g, u = H.grid(m4, root, form == "late")
        rows, cols = g["c"].index, g["c"].columns
        score = place(pd.read_pickle(path).reindex(index=rows, columns=cols), u)
        print(f"\n=== {form}")
        for name, sig in books.items():
            w = B.weights(sig, m, uni).reindex(columns=cols).fillna(0.0)
            want = w.reindex(rows.floor("D")).set_axis(rows).fillna(0.0).to_numpy()

            def net(held: np.ndarray, g=g, rows=rows, cols=cols) -> pd.DataFrame:
                return H.daily(B.pnl(pd.DataFrame(held, rows, cols), g)) * 100

            base, (held, share) = net(want), timed(want, score)
            t = net(held)
            print(f"\n{name}: {share:.0%} of the wanted trades wait; the daily grid gives "
                  f"{B.pnl(w, m)['net'].loc[four].mean() * 100:+.4f}")
            for n, s in SPANS.items():
                d = (t["net"] - base["net"]).loc[s].dropna().to_numpy()
                lo, hi = ci95(d)
                print(f"  {n:10s} base {base['net'].loc[s].mean():+.4f} timed {t['net'].loc[s].mean():+.4f} "
                      f"difference {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
                seen[form, name, n] = (d.mean(), lo, hi)
            for k, v in (("base", base), ("timed", t)):
                line = E.line(v["net"].loc[four] / 100)
                print(f"  {k:5s}", v.loc[four].mean().round(4).to_dict(), "Sharpe", round(line["sr_year"], 2), "max DD",
                      round(line["maxdd"], 1))
            rng = np.random.default_rng(0)
            blind = [(net(timed(want, shuffle(score, rng))[0])["net"] - base["net"]).loc[four].mean()
                     for _ in range(DRAWS if form == "late" else 10)]
            seen[form, name, "beats"] = int((seen[form, name, "four years"][0] > np.array(blind)).sum())
            print(f"  placebo: mean {np.mean(blind):+.4f}, highest {max(blind):+.4f}; "
                  f"beaten {seen[form, name, 'beats']} of {len(blind)}", flush=True)
    d, lo, hi = seen["late", "MASTER", "four years"]
    both = min(seen["late", "MASTER", n][0] for n in ("2022-24", "2024-26")) > 0
    if lo > 0 and both and seen["late", "MASTER", "beats"] >= 38 and seen["late", "LONGTRAIN", "four years"][0] > 0:
        print("\nVERDICT: TIMING PAYS")
    else:
        print("\nVERDICT:", "NOT WORTH IT" if hi < 0.010 or d <= 0 else "UNDECIDED")


if __name__ == "__main__":
    main()
