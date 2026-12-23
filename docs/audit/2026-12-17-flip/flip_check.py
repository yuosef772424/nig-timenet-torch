"""Round 2 of the flip study (PREREGISTERED.md "Round 2"). Usage (Colab):
python flip_check.py ARTIFACT OUT_DIR SEED ARM
One seed and arm: trains as flip_real.py, then (1) the agreement corr(mu, -mu(mirror)) on TEST under the full mirror
and under one change at a time (unmirror a mirrored group / also reflect a kept feature), (2) the top / bottom 10 %
long-short gross on VAL and TEST of mu, of -mu(mirror) and of the symmetrised mean."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.core.schema import LAST_COLUMNS
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.model.architectures import ModelSettings
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.settings import RunSettings

MU = head_spec("nig_regression", "close").output_keys["mu"]
REFLECT = ("close", "RSI_14", "MFI_14", "POS_50", "SUPERT_STRETCH_10", "MKT_BREADTH_24", "MOM_ORTH_NATR")
SWAP = ("DMP_14", "DMN_14")


def make_mirror(features, x_train, reflect, swap: bool):
    idx = {f: i for i, f in enumerate(features)}
    flat = x_train[..., :len(features)].reshape(-1, len(features))
    take = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:2_000_000]]
    centre = {f: float(take[:, idx[f]].median()) for f in features}

    def mirror(x):
        out = x.clone()
        for f in reflect:
            out[..., idx[f]] = 2.0 * centre[f] - x[..., idx[f]]
        if swap:
            a, b = idx[SWAP[0]], idx[SWAP[1]]
            out[..., a], out[..., b] = x[..., b], x[..., a]
        return out
    return mirror


def predict(run, stage, x):
    tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx[stage], x, run.ident, run.device, stage=stage,
                                 train_end=run.bounds[0], chunk=run.settings.evaluation.chunk, fold=run.fold)
    return tab[MU].to_numpy(np.float64), pd.DatetimeIndex(tab["timestamp"]).asi8


def tails(score, ret, ts, share=0.1) -> float:
    f = pd.DataFrame({"r": ret, "m": score, "t": ts})
    f["q"] = f.groupby("t")["m"].rank(pct=True)
    g = f.groupby("t").apply(lambda d: d.loc[d.q > 1 - share, "r"].mean() - d.loc[d.q <= share, "r"].mean())
    return float(g.dropna().mean())


def main() -> None:
    art, out, seed, arm = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    s = RunSettings(run_dir=str(out / f"{arm}-s{seed}"), data=LoaderSettings(name=art, local_dir=""))
    s = updated(s, {"train.epochs": 8, "train.device": "cuda" if torch.cuda.is_available() else "cpu",
                    "split.cross_section": True, "train.seed": seed, "train.cross_section_loss": "rank_ic",
                    "train.selection_metric": "val_rank_ic_reg", "train.early_stop.patience": 3,
                    "evaluation.battery.enabled": False, "split.max_rows": 100000, "split.top_coins": 100,
                    "data.input_timeframes": ("4h",), "train.batch_size": 512, "train.lr": 3e-4,
                    **({"split.target_mode": "relative"} if arm == "R" else {}),
                    "model": ModelSettings("modular", {"preset": ["relative"]})})
    run = steps.build(steps.prepare(s, out / f"{arm}-s{seed}-out"))
    steps.fit(run)
    feats = list(run.dataset["feature_order"])
    kept = [f for f in feats if f not in REFLECT and f not in SWAP]
    full = make_mirror(feats, run.x["train"], REFLECT, True)
    rec = {"arm": arm, "seed": seed, "agreement": {}, "tails": {}}
    for stage in ("val", "test"):
        if stage not in run.x:
            run.x[stage], run.y[stage] = run.inputs_of(stage)
        idx = np.asarray(run.idx[stage])
        lc = np.asarray(run.dataset["last_candles"])[idx]
        ret = lc[:, LAST_COLUMNS.index("future_close")] / lc[:, LAST_COLUMNS.index("last_close")] - 1.0
        mu, ts = predict(run, stage, run.x[stage])
        mu_m, _ = predict(run, stage, full(run.x[stage]))
        rec["tails"][stage] = {"plain": tails(mu, ret, ts), "mirror_negated": tails(-mu_m, ret, ts),
                               "symmetrised": tails((mu - mu_m) / 2, ret, ts)}
        if stage == "test":
            ag = {"full": float(np.corrcoef(mu, -mu_m)[0, 1])}
            for f in REFLECT:
                m = make_mirror(feats, run.x["train"], [g for g in REFLECT if g != f], True)
                ag[f"unmirror {f}"] = float(np.corrcoef(mu, -predict(run, stage, m(run.x[stage]))[0])[0, 1])
            m = make_mirror(feats, run.x["train"], REFLECT, False)
            ag["unmirror DMP/DMN swap"] = float(np.corrcoef(mu, -predict(run, stage, m(run.x[stage]))[0])[0, 1])
            for f in kept:
                m = make_mirror(feats, run.x["train"], [*REFLECT, f], True)
                ag[f"reflect {f}"] = float(np.corrcoef(mu, -predict(run, stage, m(run.x[stage]))[0])[0, 1])
            rec["agreement"] = ag
    print(json.dumps(rec), flush=True)
    with open(out / "results.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
