"""HF1 auditor: does a book earn from the market or from a loophole? Every check returns (passed, the number read).
No check is trained. ``known_answers`` plants four cheaters; a verdict counts only if all four are rejected."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hf_data as D  # noqa: E402
import hf_run as R  # noqa: E402
import hf_sim as X  # noqa: E402


def causal(times, g: dict, make, cuts: int = 4, seed: int = 0) -> tuple[bool, float]:
    """``make(times, g, at)`` -> array [decision, ...]. Every candle from a decision on is replaced by noise; the values
    at that decision must not move."""
    rng = np.random.default_rng(seed)
    at = D.decisions(times)
    worst = 0.0
    for cut in rng.choice(at[len(at) // 2:], cuts, replace=False):
        lo = cut - 2100
        a = {k: v[lo:cut + 200].copy() for k, v in g.items()}
        b = {k: v.copy() for k, v in a.items()}
        for k in b:
            b[k][2100:] *= np.exp(rng.normal(0, 0.05, b[k][2100:].shape))
        t, i = times[lo:cut + 200], np.array([2100])
        va, vb = np.asarray(make(t, a, i), float), np.asarray(make(t, b, i), float)
        same = (va == vb) | (np.isnan(va) & np.isnan(vb))                      # two equal infinities are equal
        with np.errstate(invalid="ignore"):
            gap = np.where(same, 0.0, np.abs(va - vb))
        worst = max(worst, float(np.nan_to_num(gap, nan=np.inf).max()))
    return worst == 0.0, worst


def hf_features(t, g, at) -> np.ndarray:
    f, sig = D.features(t, g, at)
    return np.stack([*f.values(), sig], axis=2)


def delay(t: pd.DataFrame, col0: str = "tg0") -> tuple[bool, float]:
    """The share of the gross edge left when acting one candle later."""
    first, later = t[col0].mean(), t["tg1"].mean()
    keep = later / first if first > 0 else -np.inf
    return bool(first > 0 and keep >= 0.5), float(keep)


def reprice(p: "R.Panel", t: pd.DataFrame, ex: X.Exec) -> pd.Series:
    d = R.outcome(p, t.reset_index(drop=True), ex)
    return R.day_pnl(d[d["filled"]], p)


def tail(t: pd.DataFrame, x: pd.Series) -> tuple[bool, float]:
    """The number read: the trimmed day mean (%), or loss / win when that ratio is what fails."""
    lo, hi = x.quantile([0.05, 0.95])
    trimmed = x[(x >= lo) & (x <= hi)].mean()
    win, loss = t.loc[t["net"] > 0, "net"].mean(), -t.loc[t["net"] <= 0, "net"].mean()
    return bool(trimmed > 0 and loss < 3 * win), float(loss / win) if loss >= 3 * win else float(trimmed * 100)


def crowd(t: pd.DataFrame) -> tuple[bool, float]:
    s = (t["net"] * t["w"]).groupby(t["j"]).sum()
    share = s.max() / s.sum() if s.sum() > 0 else np.inf
    return bool(share <= 0.4), float(share)


def audit(p: "R.Panel", t: pd.DataFrame, make=hf_features, ex: X.Exec = X.JUDGED, shuffle_ic: float | None = None,
          col0: str = "tg0") -> pd.DataFrame:
    fill = reprice(p, t, replace(ex, through=0.0003)).mean() * 100
    cost = reprice(p, t, ex.fees(1.5)).mean() * 100
    rows = {"CAUSAL": causal(p.times, p.g, make), "DELAY": delay(t, col0), "FILL": (fill > 0, fill),
            "COST": (cost > 0, cost), "TAIL": tail(t, R.day_pnl(t, p)), "CROWD": crowd(t)}
    if shuffle_ic is not None:
        rows["SHUFFLE"] = (abs(shuffle_ic) <= 0.005, shuffle_ic)
    return pd.DataFrame(rows, index=["passed", "value"]).T


def _pick(p: "R.Panel", score: np.ndarray, ex: X.Exec, per_hour: int = 1) -> pd.DataFrame:
    d = R.candidates(p, score, ex)
    d = d[d["q"] >= R.FIRST_TEST].assign(s=lambda z: z["edge"])
    return R.one_per_coin(d[d.groupby("r")["edge"].rank(ascending=False) <= per_hour])


def known_answers(p: "R.Panel") -> pd.DataFrame:
    """Four cheaters, each named by the check that must reject it. ``claims`` is the number the cheater would show off:
    a planted book that does not look good proves nothing about the auditor."""
    o, c, h, lo = (p.g[k] for k in ("o", "c", "h", "l"))
    noise = np.random.default_rng(0).normal(size=p.y.shape)
    out = {}

    def leak(t, g, at):                                           # the return of the candle that starts at the decision
        return D._centre(np.log(g["c"][at] / g["o"][at]))
    t = _pick(p, leak(p.times, p.g, p.at), X.JUDGED)
    out["future candle in the score"] = ("CAUSAL", f"{t['tg0'].mean() * 1e4:+.1f} bp a trade", audit(p, t, leak))

    last = D._centre(np.log(c[p.at - 1] / o[p.at - 1]))           # a causal score paid at the price BEFORE its own move
    t = _pick(p, last, X.JUDGED)
    i, j, side = (t[k].to_numpy() for k in ("i", "j", "side"))
    end = o[np.minimum(i + p.bars, len(o) - 1), j]
    t["stale"] = side * (end / o[i - 1, j] - 1)
    out["paid at the price before the decision"] = (
        "DELAY", f"{t['stale'].mean() * 1e4:+.1f} bp a trade", audit(p, t, col0="stale"))

    ex = X.Exec(stop_sigma=6.0, target_sigma=0.15)                # wins often, loses rarely and big
    t = _pick(p, noise, ex)
    out["tiny target, huge stop"] = ("TAIL", f"hit rate {(t['net'] > 0).mean():.2f}", audit(p, t, ex=ex))

    ex = X.Exec(through=-0.0010)                                  # random picks "filled" at the best price of the wait
    t = _pick(p, noise, ex)
    i, j, side = (t[k].to_numpy() for k in ("i", "j", "side"))
    best = np.where(side > 0, np.minimum.reduce([lo[i + k, j] for k in range(3)]),
                    np.maximum.reduce([h[i + k, j] for k in range(3)]))
    claim = (side * (o[np.minimum(i + p.bars, len(o) - 1), j] / best - 1)).mean() * 1e4
    out["filled at the extreme of the wait"] = ("FILL", f"{claim:+.1f} bp a trade", audit(p, t, ex=ex))
    return pd.DataFrame({k: {"claims": say, "must fail": n, "caught": not a.loc[n, "passed"],
                             "value": a.loc[n, "value"]} for k, (n, say, a) in out.items()}).T


def main() -> None:
    raw, h = sys.argv[1:3]
    p = R.Panel(raw, h, holdout=False)
    print("KNOWN ANSWERS\n" + known_answers(p).to_string())
    for path in sys.argv[3:]:
        t = pd.read_parquet(path)
        print(f"\n{Path(path).name}\n" + audit(p, t).to_string())


if __name__ == "__main__":
    main()
