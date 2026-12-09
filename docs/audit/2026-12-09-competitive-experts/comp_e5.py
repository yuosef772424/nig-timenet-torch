"""Competitive experts on E5 (see PREREGISTERED.md): arms x seeds, one JSON line per run. Usage:
python comp_e5.py OUT_DIR ARM[,ARM...] SEED[,SEED...] [EPOCHS]"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.data_io.synthetic_regime import RegimeSyntheticSettings, write_regime_synthetic
from nig_timenet_torch.model.architectures import ModelSettings
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.panel_report import group_reading
from nig_timenet_torch.workflow.settings import RunSettings

ARMS = {"A0": [], "A1": ["moe2"], "C1": ["comp2"], "C2": ["comp2_nobal"], "C3": ["comp4"]}
BASE = ["small", "relative", "market"]


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """MI in nats between two discrete vectors."""
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    joint = np.zeros((len(ua), len(ub)))
    np.add.at(joint, (ia, ib), 1.0)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())


@torch.no_grad()
def chosen_experts(run, stage: str) -> np.ndarray:
    """The router's argmax expert of every row of the stage (eval mode, the model's restored best weights)."""
    run.table(stage)                          # fills run.x[stage]
    model = run.trainer.model.eval()
    x, picks = run.x[stage], []
    for i in range(0, len(x), 4096):
        flow = model.forward_flow(x[i:i + 4096].to(run.device))
        picks.append(flow.get("gates", "comp_e5").argmax(-1).cpu())
    return torch.cat(picks).numpy()


def one_run(art: Path, out: Path, arm: str, seed: int, epochs: int) -> dict:
    s = RunSettings(run_dir=str(out / f"{arm}-s{seed}"), data=LoaderSettings(name=str(art), local_dir=""))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = updated(s, {"train.epochs": epochs, "train.device": dev, "split.cross_section": True, "train.seed": seed,
                    "train.cross_section_loss": "rank_ic", "train.selection_metric": "val_rank_ic_reg",
                    "train.early_stop.patience": 3, "evaluation.battery.enabled": False,
                    "model": ModelSettings("modular", {"preset": BASE + ARMS[arm]})})
    t0 = time.time()
    run = steps.run_all(s, out / f"{arm}-s{seed}-out")
    tab = run.table("test")
    reading = group_reading(tab, run.dataset, run.idx["test"], "oracle_regime_id")
    regime = np.asarray(run.dataset["oracle_regime_id"])[run.idx["test"]]
    mu = tab[head_spec("nig_regression", "close").output_keys["mu"]].to_numpy()
    rec = {"arm": arm, "seed": seed, "epochs_done": run.result.epochs_done, "best_epoch": run.result.best_epoch,
           "minutes": round((time.time() - t0) / 60, 1),
           "ratio": {g: reading[g]["ratio"] for g in reading}, "ic": {g: reading[g]["model_rank_ic"] for g in reading},
           "oracle_ic": {g: reading[g]["oracle_rank_ic"] for g in reading}, "up_share": float((mu > 0).mean()),
           "history": [{k: h[k] for k in h if k in ("epoch", "train_raw_loss", "val_raw_loss", "selection_metric")}
                       for h in run.result.history]}
    if ARMS[arm]:
        pick = chosen_experts(run, "test")
        rec["expert_share_test"] = [float((pick == e).mean()) for e in range(int(pick.max()) + 1)]
        rec["mi_test_regime"] = mutual_information(pick, regime)
        rec["mi_by_regime"] = {str(g): [float((pick[regime == g] == e).mean()) for e in range(int(pick.max()) + 1)]
                               for g in np.unique(regime)}
        rec["router_stats"] = run.trainer.model.router_stats()
    return rec


def main() -> None:
    out, arms, seeds = Path(sys.argv[1]), sys.argv[2].split(","), [int(v) for v in sys.argv[3].split(",")]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    out.mkdir(parents=True, exist_ok=True)
    art = out / "e5.dataset"
    if not art.exists():
        write_regime_synthetic(art, RegimeSyntheticSettings(seed=1), source_commit="0" * 40)
    for seed in seeds:                                   # seeds are the outer loop: a cut job keeps a full seed
        for arm in arms:
            rec = one_run(art, out, arm, seed, epochs)
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec[k] for k in ("arm", "seed", "ratio", "up_share", "minutes")}), flush=True)


if __name__ == "__main__":
    main()
