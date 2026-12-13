"""Round LIVE parity check (2026-12-12): does the bot's live chain (raw 1 h candles -> data.build.build_live -> the
exported seeds -> seed-mean margin / difficulty, `trade.signals`) give the numbers the training run saved for the same
(time, coin)? For a few test timestamps tau of the fold, the candles are cut at two clocks: before tau + 4 h (the bar
whose open is tau has closed) and before tau (that bar not yet seen); the clock that matches tells what `timestamp`
means and proves the bot sees no future bar. Printed: max |diff| of the margin and the difficulty per clock.
Usage: live_parity.py MODEL_DIR RAW_1H_DIR STUDY_OUT FOLD [N_TIMES]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.data.build import build_live
from nig_timenet_torch.data.sources import frames_loader
from nig_timenet_torch.trade.signals import DIFFICULTY, LOGITS, Ensemble, ensemble_rows

HISTORY = 9600


def raw_frames(raw_dir: Path, coins) -> dict:
    out = {}
    for c in coins:
        df = pd.read_csv(raw_dir / f"{c}.csv")
        df.index = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
        df.index.name = "timestamp"
        out[c] = df[["open", "high", "low", "close", "volume", "quote_volume", "trades"]].astype(float)
    return out


def saved_rows(study_out: Path, fold: int, seeds) -> pd.DataFrame:
    parts = []
    for k in seeds:
        t = pd.read_parquet(study_out / f"fold_{fold:03d}_seed_{k}" / "test_table.parquet")
        lg = t[LOGITS].to_numpy()
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        parts.append(pd.DataFrame({"time": t["timestamp"], "coin": t["asset"].astype(str),
                                   "margin": p[:, 0] - p[:, 1], "difficulty": t[DIFFICULTY]}))
    return pd.concat(parts).groupby(["time", "coin"], as_index=False)[["margin", "difficulty"]].mean()


def main(model_dir, raw_dir, study_out, fold, n_times=4):
    ens = Ensemble.load(model_dir)
    seeds = [int(s.split("_")[1]) for s in ens.spec["seeds"]]
    frames = raw_frames(Path(raw_dir), ens.coins)
    ref = saved_rows(Path(study_out), int(fold), seeds)
    times = sorted(ref["time"].unique())
    pick = [times[int(i)] for i in np.linspace(len(times) * 0.1, len(times) - 2, int(n_times))]
    s = ens.settings
    for tau in pick:
        want = ref[ref["time"] == tau].set_index("coin")
        for label, clock in (("cut tau+4h", tau + pd.Timedelta("4h")), ("cut tau", tau)):
            cut = {c: f[f.index < clock].tail(HISTORY) for c, f in frames.items()}
            try:
                ds = build_live(s, frames_loader(cut, s.source), ens.coins, last_n=3)
                got = ensemble_rows(ens, ds)
            except Exception as e:
                print(f"{tau} {label}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            g = got[got["time"] == tau].set_index("coin")
            common = want.index.intersection(g.index)
            if not len(common):
                print(f"{tau} {label}: no live row at tau (newest live {got['time'].max()})", flush=True)
                continue
            dm = float((g.loc[common, "margin"] - want.loc[common, "margin"]).abs().max())
            dd = float((g.loc[common, "difficulty"] - want.loc[common, "difficulty"]).abs().max())
            top = (g.loc[common, "margin"].idxmax(), want.loc[common, "margin"].idxmax(),
                   g.loc[common, "margin"].idxmin(), want.loc[common, "margin"].idxmin())
            print(f"{tau} {label}: {len(common)} coins, max |d margin| {dm:.2e}, max |d difficulty| {dd:.2e}, "
                  f"long live/saved {top[0]}/{top[1]}, short live/saved {top[2]}/{top[3]}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
