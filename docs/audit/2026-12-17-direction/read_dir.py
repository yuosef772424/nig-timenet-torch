"""Reader of the DIR round (PREREGISTERED.md). Usage (on Colab): python read_dir.py ARTIFACT OUT_JSON ARM=OUT [...]
Per arm, fold and seed, on TEST (absolute path, and ``rel_`` = the path minus its timestamp's median path):
first-passage accuracy (resolved rows) against always-up / always-down; the owner's
trade (exit at the first bar beyond the round trip, else bar 5) net per trade for the model's side against
always-long / always-short / a coin flip; the share called long against the label's share up."""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.costs import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.data_io.loading import LoaderSettings, load_dataset
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.trainer.objectives import (
    PATH_KEY,
    deep_side_scores,
    first_passage_labels,
    first_profit_payoffs,
)

FOLD = re.compile(r"fold_(\d+)_seed_(\d+)")
LOGITS = head_spec("decision", "close").output_keys["logits"]


def paths(artifact: str) -> pd.DataFrame:
    """The path closes (columns 0..K-1) and, when the artifact has them, the deep-side score of the next bar
    (column "deep1"), per (timestamp, coin)."""
    ds = load_dataset(LoaderSettings(name=artifact, local_dir="")).dataset
    lc = np.asarray(ds["last_candles"])
    key = pd.MultiIndex.from_arrays([lc[:, TS_COL].astype(np.int64), row_coins(ds, np.arange(len(lc))).astype(str)])
    out = pd.DataFrame(np.asarray(ds[PATH_KEY], np.float64), index=key)
    if "trail_vol" in ds:
        out["trail_vol"] = np.asarray(ds["trail_vol"], np.float64)
    if "path_high" in ds:
        out["deep1"] = deep_side_scores(torch.as_tensor(np.asarray(ds["path_high"])),
                                        torch.as_tensor(np.asarray(ds["path_low"])), 1).numpy()
    return out


def _auc(score: np.ndarray, up: np.ndarray) -> float:
    """Rank AUC of ``score`` for the up label (0.5 = no ordering; argmax-free, so it reads a model that calls one
    side everywhere)."""
    n1, n0 = int(up.sum()), int((~up).sum())
    if not n1 or not n0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[up].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _side_scores(long_side: np.ndarray, p: torch.Tensor, tag: str, gap: np.ndarray) -> dict:
    rt = 2.0 * DEFAULT_COST_PER_SIDE
    up, resolved = (v.numpy() for v in first_passage_labels(p, rt))
    pay_l, pay_s = (v.numpy() for v in first_profit_payoffs(p, rt, DEFAULT_COST_PER_SIDE))
    r = resolved.astype(bool)
    model_pay = np.where(long_side, pay_l, pay_s)
    return {f"{tag}resolved": float(r.mean()), f"{tag}label_up": float(up[r].mean()),
            f"{tag}acc": float((long_side[r] == (up[r] > 0)).mean()), f"{tag}acc_up": float(up[r].mean()),
            f"{tag}acc_down": float(1 - up[r].mean()), f"{tag}pay": float(model_pay.mean()),
            f"{tag}pay_long": float(pay_l.mean()), f"{tag}pay_short": float(pay_s.mean()),
            f"{tag}pay_flip": float(((pay_l + pay_s) / 2).mean()), f"{tag}hit": float((model_pay > 0).mean()),
            f"{tag}auc": _auc(gap[r], up[r] > 0)}


def score(tab: pd.DataFrame, pa: pd.DataFrame) -> dict:
    ts = pd.DatetimeIndex(tab["timestamp"]).asi8
    both = pa.reindex(pd.MultiIndex.from_arrays([ts, tab["asset"].astype(str).to_numpy()]))
    deep = both.pop("deep1").to_numpy() if "deep1" in both else None
    tv = both.pop("trail_vol").to_numpy() if "trail_vol" in both else None
    path = both.to_numpy()
    ok = np.isfinite(path).all(axis=1)
    gap = (tab[f"{LOGITS}_0"].to_numpy() - tab[f"{LOGITS}_1"].to_numpy())[ok]
    long_side = gap > 0
    p = torch.as_tensor(path[ok])
    tsk = ts[ok]
    med = pd.DataFrame(path[ok]).groupby(tsk).transform("median").to_numpy()
    out = {"rows": int(ok.sum()), "missing": int((~ok).sum()), "call_long": float(long_side.mean())}
    out.update(_side_scores(long_side, p, "", gap))
    # the market-relative reading (round 2): the coin's path minus its timestamp's median path, bar by bar
    out.update(_side_scores(long_side, torch.as_tensor(path[ok] - med), "rel_", gap))
    vol_k = float(os.environ.get("VOL_K", "0"))
    if vol_k and tv is not None:     # the relative label at the run's volatility barrier (dfprv arms)
        thr = torch.clamp_min(torch.as_tensor(vol_k * tv[ok])[:, None], 2.0 * DEFAULT_COST_PER_SIDE)
        up, res = (v.numpy() for v in first_passage_labels(torch.as_tensor(path[ok] - med), thr))
        r = res.astype(bool)
        out.update({"volrel_resolved": float(r.mean()), "volrel_acc": float((long_side[r] == (up[r] > 0)).mean()),
                    "volrel_up": float(up[r].mean()), "volrel_auc": _auc(gap[r], up[r] > 0),
                    "gap_sd": float(gap.std())})
    if deep is not None:            # the deep side of the next bar (shooting star / hammer), absolute and relative
        d = deep[ok]
        dr = d - pd.Series(d).groupby(tsk).transform("median").to_numpy()
        for tag, v in (("deep_", d), ("deep_rel_", dr)):
            up = v > 0
            out.update({f"{tag}acc": float((long_side == up).mean()), f"{tag}up": float(up.mean())})
    return out


def main() -> None:
    pa = paths(sys.argv[1])
    res = {}
    for spec in sys.argv[3:]:
        arm, out = spec.split("=", 1)
        rows = []
        for d in sorted(Path(out).glob("fold_*_seed_*")):
            if (d / "test_table.parquet").exists():
                f, s = map(int, FOLD.fullmatch(d.name).groups())
                rows.append({"fold": f, "seed": s, **score(pd.read_parquet(d / "test_table.parquet"), pa)})
        res[arm] = rows
        print(arm, len(rows), flush=True)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
