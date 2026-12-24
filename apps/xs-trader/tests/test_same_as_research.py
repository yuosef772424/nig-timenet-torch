"""The phone's engine against the research code (pandas, PyTorch, LightGBM) on real candles.
``python tests/test_same_as_research.py ROOT DAY [DAY ...]`` from ``apps/xs-trader``; ROOT as ``lab/xs/xs_paper.py`` fills it.
Needs the research project around this folder; the phone does not need this file."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "lab" / "xs")]
import xs_fetch as F  # noqa: E402
import xs_paper as P  # noqa: E402
import xs_pick as K  # noqa: E402
import xs_run as R  # noqa: E402
import xs_short as Z  # noqa: E402

from app import engine as E  # noqa: E402
from app.candles import DAY, Candles  # noqa: E402


def main() -> None:
    root, days = sys.argv[1], [pd.Timestamp(d) for d in sys.argv[2:]]
    m, uni, names, x, _ = R.prepare(root, Path("."), holdout=True)
    at = uni.index.get_indexer(days)
    ranks = P.signal(m, uni, x, names, at)
    sig = sum(ranks[1:], ranks[0]) / len(ranks)
    risk = Z.predict(m, uni, ~uni.columns.isin(json.loads(F.HOLDOUT.read_text())["sealed"]), days[0])
    b = Z.books(sig, m, uni, risk, P.SHARES["all"])
    atr, net = K.atr(m).to_numpy(), E.load_model()
    a = {k: m[k].to_numpy() for k in ("o", "h", "l", "c", "qv", "vwap", "fund")}
    bad = 0
    for d in at:
        t = time.time()
        p = E.predict(a, uni.index.to_numpy().astype("datetime64[D]"), list(uni.columns), net, d)
        t = time.time() - t
        want = {"score": sig.to_numpy()[d], "risk": np.where(uni.to_numpy()[d], risk[d], np.nan), "plain": b["raw"].to_numpy()[d],
                "weight": b["cut"].to_numpy()[d], "atr": atr[d]}
        u = uni.to_numpy()[d]
        gap = {k: float(np.nanmax(np.abs(p[k][u] - v[u]) / (np.abs(v[u]) if k == "atr" else 1))) for k, v in want.items()}
        same = (np.sign(p["weight"]) == np.sign(want["weight"])).all() and (p["universe"] == u).all()
        bad += not same or gap["weight"] > 1e-4 or gap["risk"] > 1e-6
        print(uni.index[d].date(), "coins", u.sum(), "trades", int((p["weight"] != 0).sum()), "the same trades", bool(same),
              "largest gap", {k: f"{v:.1e}" for k, v in gap.items()}, f"{t:.1f} s")
    # the last day again, from raw candles through the phone's own data layer
    box, end = Candles(Path("none.npz")), int(days[-1].value // 10**6)
    for f in (Path(root) / "raw4h").glob("*.parquet"):
        if f.stem not in R.X.NOT_COINS:
            r = pd.read_parquet(f)[["t", "o", "h", "l", "c", "qv"]].to_numpy(float)
            box.rows[f.stem] = r[(r[:, 0] < end) & (r[:, 0] >= end - 225 * DAY)]
    box.rows = {c: r for c, r in box.rows.items() if len(r)}
    paid = [{"symbol": f.stem, "fundingTime": t, "fundingRate": v} for f in (Path(root) / "fund").glob("*.parquet")
            for t, v in pd.read_parquet(f)[["calc_time", "last_funding_rate"]].to_numpy() if end - 10 * DAY <= t <= end]
    mine, when, coins = box.daily(end, paid)
    p = E.predict(mine, when, coins, net)
    a, w = (pd.Series(v, c) for v, c in ((p["weight"], coins), (b["cut"].to_numpy()[at[-1]], uni.columns)))
    gap = a.sub(w, fill_value=0).abs().max()
    bad += gap > 1e-4
    print("from raw candles:", when[-1], "trades", int((a != 0).sum()), f"largest gap in the weights {gap:.1e}")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
