"""The cuts of ``trim.py`` on the two wide models before OWNMSE (owner's question 2026-12-24, information and no rule):
DIRECTW depth 2 (2024-26 only, it has no earlier quarters) and DIRECT158, beside MASTER on 2024-26.
``python trim_wide.py ROOT RUNS`` from the checkout's root, with ``trim.py`` in the same folder."""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import trim

sys.path.insert(0, "lab/direct")
import wide_read  # noqa: E402

B, E, T, X = trim.B, trim.E, trim.T, trim.X


def job(a: tuple) -> tuple:
    name, span, sig = a
    T.BOTH = span
    m, w = trim.G["m"], B.weights(sig, trim.G["m"], trim.G["uni"], hold=1)
    fund, px = m["fund"][::-1].rolling(B.HOLD, min_periods=1).sum()[::-1], m["px"].ffill()
    trim.G["hold"] = (px.shift(-B.HOLD) / px - 1 - fund).reindex_like(w).loc[span].to_numpy()
    day = B.pnl(B.weights(sig, m, trim.G["uni"]), m).loc[span, "net"] * 100
    x, n = day.to_numpy(), len(day)
    i = (np.random.default_rng(0).integers(0, n - 4, (2000, n // 5 + 1))[:, :, None] + np.arange(5)).reshape(2000, -1)[:, :n]
    c = round(n * trim.CUT)
    b = np.sort(x[i], axis=1)[:, c:n - c].mean(axis=1)
    return name, trim.one(sig), np.quantile(b, [0.05, 0.95])


def main() -> None:
    root, runs = sys.argv[1], Path(sys.argv[2])
    m = X.load(root)
    uni = X.universe(m)
    trim.G.update(m=m, uni=uni, ret=(m["px"].shift(-1) / m["px"] - 1).fillna(0.0))
    j, both = T.SPANS["2024-26"], T.BOTH
    w = [wide_read.signal(runs / f"directw-001/D2_s{s}", uni.index, uni.columns).where(uni).rank(axis=1, pct=True)
         for s in (0, 1, 2)]
    d = E.mean_rank(E.seeds(runs / "direct158-001 (1)", uni, "direct158", (0, 1, 2)))
    f, n, i = T.ARMS["MASTER"]
    jobs = [("DIRECTW 2024-26", j, E.mean_rank(w)), ("DIRECT158 four years", both, d), ("DIRECT158 2024-26", j, d),
            ("MASTER 2024-26", j, E.mean_rank(E.seeds(runs / f, uni, n, i)))]
    jobs += [(f"RANDOM {k} 2024-26", j, pd.DataFrame(np.random.default_rng(1000 + k).normal(size=uni.shape), uni.index,
                                                     uni.columns).ewm(span=20).mean()) for k in range(10)]
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ex:
        got = list(ex.map(job, jobs))
    keep = [("trades", "all"), ("trades", "both cut"), ("long trades", "all"), ("long trades", "both cut"), ("short trades", "all"),
            ("short trades", "both cut"), ("coins", "both cut"), ("days", "all"), ("days", "both cut"),
            ("days", "5 % of the winning and of the losing days, the largest"), ("days", "best cut only")]
    col = {"trades": "net a trade %", "long trades": "net a trade %", "short trades": "net a trade %",
           "coins": "% of capital a day", "days": "net a day of those left %"}
    t = pd.DataFrame({k: {" ".join(c)[:40]: v[c][col[c[0]]] for c in keep} | {"day cut lo": ci[0], "day cut hi": ci[1]}
                      for k, v, ci in got})
    r = [c for c in t if c.startswith("RANDOM")]
    t["RANDOM mean"], t["RANDOM highest"] = t[r].mean(axis=1), t[r].max(axis=1)
    print(t.drop(columns=r).to_string(float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
