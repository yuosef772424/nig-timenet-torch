"""Flip probe (owner 2026-12-17: "flip the chart"): does a model that sees the mirrored chart keep its skill and lose
its lean? Usage: python flip_probe.py OUT_DIR SEED[,SEED...] [EPOCHS] [ARM: A0 | R]

On E4 (inputs per bar [log(H / prev C), log(L / prev C), log(C / prev C)]) the mirror of a chart is exact:
H' = -L, L' = -H, C' = -C, so the mirrored window is (-x1, -x0, -x2). Trains the arm once (no change to training),
then reads TEST with the close mean of (a) the window, (b) the mirrored window, (c) the symmetrised mean
(mu(x) - mu(mirror x)) / 2, which by construction calls up on a window exactly when it calls down on its mirror."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.core.schema import reg_label_key
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.data_io.synthetic import oracle_keys
from nig_timenet_torch.data_io.synthetic_panel import PanelSyntheticSettings, write_panel_synthetic
from nig_timenet_torch.model.architectures import ModelSettings
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.settings import RunSettings

MU = head_spec("nig_regression", "close").output_keys["mu"]


def mirror(x: torch.Tensor) -> torch.Tensor:
    """The mirrored chart of E4 windows (the LAST channel, the timestamp id of a cross-section run, is kept)."""
    out = x.clone()
    out[..., 0], out[..., 1], out[..., 2] = -x[..., 1], -x[..., 0], -x[..., 2]
    return out


def table_mu(run, x: torch.Tensor) -> np.ndarray:
    tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx["test"], x, run.ident, run.device, stage="test",
                                 train_end=run.bounds[0], chunk=run.settings.evaluation.chunk, fold=run.fold)
    return tab[MU].to_numpy(np.float64), tab["timestamp"].astype("int64").to_numpy()


def read(mu, y, ora, ts) -> dict:
    demean = lambda v: v - (np.bincount(np.unique(ts, return_inverse=True)[1], v) /       # noqa: E731
                            np.bincount(np.unique(ts, return_inverse=True)[1]))[np.unique(ts, return_inverse=True)[1]]
    return {"up": float((mu > 0).mean()), "up_true": float((y > 0).mean()), "ic": float(metrics.rank_ic(y, mu, ts)),
            "corr_oracle": float(np.corrcoef(demean(mu), demean(ora))[0, 1]),
            "slope": metrics.calibration_slope(ora, mu, ts)}


def main() -> None:
    out, seeds = Path(sys.argv[1]), [int(v) for v in sys.argv[2].split(",")]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    arm = sys.argv[4] if len(sys.argv) > 4 else "A0"
    out.mkdir(parents=True, exist_ok=True)
    art = out / "e4.dataset"
    if not art.exists():
        write_panel_synthetic(art, PanelSyntheticSettings(seed=1), source_commit="0" * 40)
    for seed in seeds:
        s = RunSettings(run_dir=str(out / f"{arm}-s{seed}"), data=LoaderSettings(name=str(art), local_dir=""))
        s = updated(s, {"train.epochs": epochs, "train.device": "cpu", "split.cross_section": True, "train.seed": seed,
                        "train.cross_section_loss": "rank_ic", "train.selection_metric": "val_rank_ic_reg",
                        "train.early_stop.patience": 99, "train.early_stop.restore_best_weights": False,
                        "evaluation.battery.enabled": False,
                        **({"split.target_mode": "relative"} if arm == "R" else {}),
                        "model": ModelSettings("modular", {"preset": ["small", "relative", "market"]})})
        run = steps.build(steps.prepare(s, out / f"{arm}-s{seed}-out"))
        steps.fit(run)
        run.x["test"], run.y["test"] = run.inputs_of("test")
        idx = np.asarray(run.idx["test"])
        y = np.asarray(run.dataset[reg_label_key("close")], np.float64)[idx]
        ora = np.asarray(run.dataset[oracle_keys("close")[0]], np.float64)[idx]
        mu, ts = table_mu(run, run.x["test"])
        mu_m, _ = table_mu(run, mirror(run.x["test"]))
        rec = {"arm": arm, "seed": seed, "plain": read(mu, y, ora, ts), "mirror_negated": read(-mu_m, y, ora, ts),
               "symmetrised": read((mu - mu_m) / 2, y, ora, ts),
               "mirror_agreement": float(np.corrcoef(mu, -mu_m)[0, 1])}
        print(json.dumps(rec), flush=True)
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
