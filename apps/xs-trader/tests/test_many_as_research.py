"""The models that lean (MANY, the leaning MASTER) on the phone, from raw candles on, against the scores PyTorch gave the same days in
the research. Prints gaps, never a result. ``python tests/test_many_as_research.py ROOT MODEL SCORES DAY [DAY ...]`` from
``apps/xs-trader``: ROOT as ``lab/xs/xs_paper.py`` fills it; MODEL ``many`` or ``masterside``; SCORES: the ``sSEED.npz`` of
``docs/audit/2026-12-25-phone-many/readers/pack_abs.py`` or ``pack_master_side.py`` (``score``: the forecasts of the days
of 2026Q2 x the coins of ROOT/arch/meta.npz)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import engine as E  # noqa: E402
from app import many as N  # noqa: E402
from app import models as M  # noqa: E402
from app.candles import DAY, daily  # noqa: E402


def main() -> None:
    root, model, scores, bad = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), 0
    names = np.load(root / "arch" / "meta.npz")["coins"]
    used, centre = (N.SEEDS, M.many_net()["centre"]) if model == "many" else ((2, 3), M.side_net()["centre"])
    seeds = [np.load(scores / f"s{k}.npz")["score"] for k in used]
    rows = {c: pd.read_parquet(root / "raw4h" / f"{c}.parquet", columns=["t", "o", "h", "l", "c", "qv"]).to_numpy(float) for c in names}
    for day in map(pd.Timestamp, sys.argv[4:]):
        end = day.value // 10**6
        cut = {c: r[(r[:, 0] < end) & (r[:, 0] >= end - 240 * DAY)] for c, r in rows.items()}
        cut = {c: r for c, r in cut.items() if len(r)}
        with E.silent():
            said = M.DAILY[model].judge(E.Day(*daily(cut, end, {}), rows=cut))
        got, up = (pd.Series({c: v[i] for c, v in said.items()}) for i in (0, 1))
        at = (day - pd.Timestamp("2026-04-01")).days
        want = sum(pd.Series(s[at], names).rank(pct=True) for s in seeds).dropna() / len(seeds)
        calls = sum(pd.Series(s[at] > c, names).where(np.isfinite(s[at])) for s, c in zip(seeds, centre, strict=True)).dropna() / len(seeds)
        lean, meant = up.mean(), calls.mean()
        bad += abs(lean - meant) > 0.02
        gap = got.sub(want).abs()
        bad += set(got.index) != set(want.index) or got.corr(want, method="spearman") < .9999
        print(day.date(), "coins", len(got), "of", len(want), f"largest gap of the place {gap.max():.1e}",
              f"order {got.corr(want, method='spearman'):.6f}", f"calls up {lean:.3f} against {meant:.3f}")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
