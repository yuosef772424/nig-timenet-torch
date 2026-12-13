"""Round X1, S2 (PREREGISTERED.md, 2026-12-08 20:16 UTC): does a feature that passed S1 add to the model's margin?

Usage: python screen_x1_s2.py FEATURES_PARQUET OUT [OUT ...]   (rolling job out dirs; their seeds are averaged)
Per fold: the margin (p_long - p_short of the decision head, as books_r11.margin) is averaged over every seed found,
on (prediction_made_at, asset). Within each timestamp the feature's rank is regressed on the margin's rank; the IC of
the residual with the next 5-bar relative return is the partial IC. The feature at a row is taken at the row's
prediction_made_at (the close of its bar), so it uses nothing later than the model's own inputs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATS = ["FUND", "TOP_LS"]
S1_SIGN = {"FUND": -1, "TOP_LS": -1}   # the sign each had in S1 (20:17 UTC)


def margin(t: pd.DataFrame) -> np.ndarray:
    lg = t[[c for c in t.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, 0] - p[:, 1]


def fold_margin(outs: list[Path], fold: int) -> pd.Series:
    parts = []
    for o in outs:
        for d in sorted(o.glob(f"fold_{fold:03d}_seed_*")):
            t = pd.read_parquet(d / "test_table.parquet")
            ts = pd.to_datetime(t["prediction_made_at"]).dt.tz_convert(None)
            parts.append(pd.Series(margin(t), index=pd.MultiIndex.from_arrays([ts, t["asset"]], names=["t", "coin"])))
    print(f"  fold {fold}: {len(parts)} seed tables")
    return pd.concat(parts, axis=1).mean(axis=1).rename("M")


def ic(x: pd.Series, y: pd.Series) -> pd.Series:
    lvl = x.index.get_level_values(0)
    num = (x * y).groupby(lvl).sum()
    den = np.sqrt((x ** 2).groupby(lvl).sum() * (y ** 2).groupby(lvl).sum())
    return num / den


def main(feat_path: Path, outs: list[Path]) -> None:
    feats = pd.read_parquet(feat_path)
    res = {f: [] for f in [*FEATS, "M"]}
    part = {f: [] for f in FEATS}
    for fold in range(7):
        j = fold_margin(outs, fold).to_frame().join(feats, how="inner").dropna(subset=["M", "REL"])
        j = j[j.groupby(level=0)["M"].transform("size") >= 15]
        lvl = j.index.get_level_values(0)
        rk = j.groupby(level=0).rank()
        rk = rk - rk.groupby(lvl).transform("mean")
        res["M"].append(ic(rk["M"], rk["REL"]).mean())
        for f in FEATS:
            g = rk[[f, "M", "REL"]].dropna()
            gl = g.index.get_level_values(0)
            beta = (g[f] * g["M"]).groupby(gl).sum() / (g["M"] ** 2).groupby(gl).sum()
            resid = g[f] - beta.reindex(gl).to_numpy() * g["M"]
            res[f].append(ic(g[f], g["REL"]).mean())
            part[f].append(ic(resid, g["REL"]).mean())
            print(f"    {f}: corr with margin {ic(g[f], g['M']).mean():+.3f}")
    print("== the margin's own IC per fold: " + " ".join(f"{x:+.3f}" for x in res["M"]))
    for f in FEATS:
        fm, pm = np.array(res[f]), np.array(part[f])
        same = int((np.sign(pm) == S1_SIGN[f]).sum())
        verdict = "PASS" if same >= 5 else "fail"
        print(f"  {f:7s} IC {fm.mean():+.4f} | partial IC {pm.mean():+.4f} per fold "
              + " ".join(f"{x:+.3f}" for x in pm) + f" | same sign as S1 {same}/7 | S2 {verdict}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
