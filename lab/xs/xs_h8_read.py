"""Round H8TRAIN (docs/audit/2026-12-24-h8train/PREREGISTERED.md): does the net trained for the next 8 hours pay?
``python lab/xs/xs_h8_read.py ROOT RUNS --seeds 2,3,4 [--look]``; RUNS holds ``early`` and ``judged``.
The way of holding is chosen on 2022-24 and judged on 2024-26. Nothing is read before every seed has all quarters."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402

WAYS = {"8 h": {"hold": 1}, "24 h": {"hold": 3}, "48 h": {"hold": 6}, "120 h": {"hold": 15},
        "band": {"hold": 1, "stay": 0.3}}
MAKER = 0.0002


def books(sig: pd.DataFrame, m: dict, uni: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {n: B.weights(sig, m, uni, window=H.WINDOW, **k) for n, k in WAYS.items()}


def table(w: dict, m: dict, span: slice) -> pd.DataFrame:
    """Per cent of capital a day. ``even``: the cost a side at which the net is 0, in %."""
    out = {}
    for n, v in w.items():
        p = H.daily(B.pnl(v, m)).loc[span]
        a = p.mean() * 100
        out[n] = {"gross": a["gross"], "fund": a["fund"], "cost": a["cost"], **E.line(p["net"]),
                  "maker": a["gross"] + a["fund"] + a["cost"] * MAKER / B.COST,
                  "even": (a["gross"] + a["fund"]) / -a["cost"] * B.COST * 100}
    return pd.DataFrame(out).T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("runs", type=Path)
    ap.add_argument("--seeds", default="2,3,4")
    ap.add_argument("--look", action="store_true")
    a = ap.parse_args()
    m4 = H.bars(a.root)
    m, uni = H.grid(m4, a.root)
    ids = tuple(int(s) for s in a.seeds.split(","))
    one = E.seeds(a.runs, uni, "master", ids)
    sig, y = E.mean_rank(one), H.label(m, uni)
    w, got = books(sig, m, uni), {}
    ic = B.rank_ic(sig, y)
    for n, span in H.SPANS.items():
        got[n] = table(w, m, span)
        print(f"\n{n}  rank IC {ic.loc[span].mean():.4f}\n" + got[n].to_string(float_format=lambda v: f"{v:.3f}"),
              flush=True)
    early, judged = got["2022-24"], got["2024-26"]
    if a.look:
        alive = [n for n in WAYS if early.loc[n, "net"] > 0 and judged.loc[n, "net"] > 0]
        print("\nLOOK:", f"GO ON ({', '.join(alive)})" if alive else "STOP")
        return
    late, _ = H.grid(m4, a.root, late=True)
    hard = {}
    for n, span in H.SPANS.items():
        hard[n] = table(w, late, span)
        print(f"\n{n}, the same positions traded four hours later\n"
              + hard[n].to_string(float_format=lambda v: f"{v:.3f}"), flush=True)
    for s, o in zip(ids, one, strict=True):
        v = books(o, m, uni)
        print(f"\nseed {s} net", {n: {k: round(float(table({k: v[k]}, m, span).loc[k, "net"]), 3) for k in WAYS}
                                  for n, span in H.SPANS.items()}, flush=True)
    way = early["net"].idxmax()
    net = H.daily(B.pnl(w[way], m))["net"]
    print(f"\nchosen on 2022-24: {way}")
    print("by quarter (%)", (net.loc[H.SPANS["FOUR YEARS"]].groupby(net.loc[H.SPANS["FOUR YEARS"]].index.to_period("Q"))
                             .sum() * 100).round(1).to_dict())
    j = judged.loc[way]
    if early.loc[way, "net"] > 0 and j["lo"] > 0 and hard["2024-26"].loc[way, "net"] > 0:
        print("VERDICT: PAYS")
    else:
        print("VERDICT:", "DOES NOT PAY" if early.loc[way, "net"] <= 0 or j["net"] <= 0 else "UNDECIDED")
    np.save(a.runs / "net_h8.npy", net.to_numpy())


if __name__ == "__main__":
    main()
