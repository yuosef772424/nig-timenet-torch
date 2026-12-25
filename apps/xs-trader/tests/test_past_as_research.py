"""The desk's past trades against the research's accounting (``lab/xs/xs_pick.py``) on real candles. Prints gaps, never a result.
``python tests/test_past_as_research.py ROOT FIRST LAST`` from ``apps/xs-trader``; ROOT as ``lab/xs/xs_paper.py`` fills it."""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "lab" / "xs")]
import xs_pick as K  # noqa: E402
import xs_run as R  # noqa: E402

from app import library as L  # noqa: E402
from app import past as P  # noqa: E402
from app.candles import DAY, KEEP  # noqa: E402
from app.sizing import choose  # noqa: E402


def main() -> None:
    root, (first, last) = Path(sys.argv[1]), sys.argv[2:4]
    a, b = P.ms(first), P.ms(last)
    end, box, fees = b + 8 * DAY, {}, {}
    for f in (root / "raw4h").glob("*.parquet"):
        if f.stem not in R.X.NOT_COINS:
            r = pd.read_parquet(f, columns=["t", "o", "h", "l", "c", "qv"]).to_numpy(float)
            r = r[(r[:, 0] < end) & (r[:, 0] >= a - KEEP * DAY)]
            if len(r):
                box[f.stem] = r
                g = root / "fund" / f"{f.stem}.parquet"
                v = pd.read_parquet(g)[["calc_time", "last_funding_rate"]].to_numpy() if g.exists() else []
                fees[f.stem] = [[int(t), float(x)] for t, x in v if a - 10 * DAY <= t < end]

    rule = {"live": True, "tick": "0.00000001", "step": "0.00000001", "min_qty": 0, "max_qty": 1e15, "min_usdt": 0}
    set_ = {"model": "master", "side": "both", "share": 10.0, "capital": 1e6, "fixed_usdt": 0, "max_trade_pct": 100, "max_gross": 9,
            "slip_pct": .3, "small": False, "small_gross": 3}
    with tempfile.TemporaryDirectory() as d:                       # through the phone's own store, with nothing to fetch
        lib = L.Library(Path(d), None)
        lib.store.keep_note("rules", dict.fromkeys(box, rule), end)
        lib.store.add((c, r, a - KEEP * DAY, end) for c, r in box.items())
        lib.store.add_fees((t, t + DAY, {c: v for c, x in fees.items() if (v := [k for k in x if t <= k[0] < t + DAY])})
                           for t in range(a - 10 * DAY, end, DAY))
        lib.judge(range(a, b + 1, DAY))
        days = [lib.day(t) for t in range(a, b + 1, DAY)]
        market = P.Market(lib.store.candles(a, end), lib.store.fees(a, end), end)
        lib.store.close()
    mine = P.replay(days, market, dict.fromkeys(box, rule), set_)["trades"]
    mine = pd.DataFrame(mine).set_index(["day", "coin"])
    m = R.X.load(str(root), holdout=True)
    m = {k: v.loc[:pd.Timestamp(end - DAY, unit="ms")] for k, v in m.items()}
    e = pd.DataFrame([{"day": pd.Timestamp(s["day"]), "book": k, "coin": r["coin"], "atr": r["atr"], "w": r["weight"] / 5}
                      for s in days for r in choose(s["coins"], "master", "both", 10.0) if r["weight"] for k in ("plain", "short")])
    t = K.results(e, m, root)[1]
    t = t.assign(day=t["day"].dt.strftime("%Y-%m-%d")).set_index(["day", "coin"]).reindex(mine.index)
    gap = {"entry": (mine["entry"] / t["entry"] - 1).abs().max(), "target": (mine["target"] / t["target"] - 1).abs().max(),
           "other exits": int(((mine["reason"] == "target") != (t["hit"] == 1)).sum()),
           "net, largest": (mine["net"] - t["net"]).abs().max(), "net, middle": (mine["net"] - t["net"]).abs().median()}
    # without the funding, which the research counts by whole days
    m["fund"] = m["fund"] * 0
    z = K.results(e, m, root)[1]
    z = z.assign(day=z["day"].dt.strftime("%Y-%m-%d")).set_index(["day", "coin"]).reindex(mine.index)
    gap["net before funding, largest"] = (mine["net"] + mine["funding"] - z["net"]).abs().max()
    print(len(days), "days", len(mine), "trades", len(z["net"].dropna()), "in the research",
          json.dumps({k: float(f"{v:.2g}") for k, v in gap.items()}))
    raise SystemExit(bool(gap["other exits"] or gap["net before funding, largest"] > 1e-6 or len(z["net"].dropna()) != len(mine)))


if __name__ == "__main__":
    main()
