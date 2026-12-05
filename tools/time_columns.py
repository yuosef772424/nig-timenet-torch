"""Time every registered column: `python -m tools.time_columns --store DIR --frame F [--rows N] [--only a,b]`.

PURPOSE:  Prints the seconds each registered past column (per-coin and panel, default params) takes on the first N rows
  of the coins of a built store, and the seconds per 100k rows, slowest last.
TAGS:     tools, timing, columns, performance, store, benchmark
PITFALLS: calls each column function directly (no engine, nothing written); per-coin columns run on the FIRST coin only,
  panel columns on every coin (N rows each); columns with required params (targets) are skipped; a slow column
  can take minutes, so use --only or a small --rows; timings include pandas and library start-up on first call.
"""

from __future__ import annotations

import argparse
import time

from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.columns import catalog as _catalog  # noqa: F401  (registers the columns)
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.reader import open_store


def _timed(comp, p, bars: dict, frame: str, frame_ms: int, rows: int) -> float:
    panel = comp.decl.get("scope", "coin") == "panel"
    t0 = time.perf_counter()
    comp.fn(bars if panel else next(iter(bars.values())), p)
    return time.perf_counter() - t0


def time_columns(store, frame: str, rows: int, only: set[str] | None = None, out=print) -> list[tuple]:
    """[(name, seconds, rows)] of the registered past columns, printed as they finish."""
    view = FrameView(open_store(store), frame)
    bars = {n: Bars(n, frame, {k: v[:rows] for k, v in view.bars(n).items()}, view.frame_ms) for n in view.coins}
    res = []
    for name in COLUMNS.names():
        comp = COLUMNS.get(name)
        if comp.decl["look"] != "past" or (only and name not in only):
            continue
        try:
            p = comp.params()
        except TypeError:
            continue
        n = next(iter(bars.values())).n
        secs = _timed(comp, p, bars, frame, view.frame_ms, rows)
        res.append((name, secs, n))
        out(f"{name:24s} {secs:9.3f} s  {n:>9,} rows  {secs / max(n, 1) * 1e5:9.3f} s/100k")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.time_columns", description=__doc__)
    ap.add_argument("--store", required=True)
    ap.add_argument("--frame", default="15m")
    ap.add_argument("--rows", type=int, default=100_000, help="rows per coin to time on (default 100000)")
    ap.add_argument("--only", default="", help="comma separated column names")
    a = ap.parse_args(argv)
    time_columns(a.store, a.frame, a.rows, set(filter(None, a.only.split(","))) or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
