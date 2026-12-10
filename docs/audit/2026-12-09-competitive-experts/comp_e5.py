"""Competitive experts on E5 (see PREREGISTERED.md): arms x seeds, one JSON line per run. Usage:
python comp_e5.py OUT_DIR ARM[,ARM...] SEED[,SEED...] [EPOCHS] [last]"""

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

ARMS = {"A0": [], "A1": ["moe2"], "C1": ["comp2"], "C2": ["comp2_nobal"], "C3": ["comp4"], "C4": ["comp2_abs"]}
BASE = ["small", "relative", "market"]
# Round 7: the models of the real-data rounds 4b / 5 (large size, lr 5e-5, 30 epochs, no early stop) on E5, trunk by arm.
BIG = {"stem.d_model": 128, "trunk.n_layers": 4, "trunk.n_heads": 8, "trunk.ffn_mult": 4, "towers.mean.width": 64,
       "towers.uncertainty.width": 64, "towers.confidence.width": 64, "towers.classification.width": 64,
       "heads.ordered_means": False}
ARMS.update({"TA0": [], "TC4NB": ["comp4_nobal"], "GA0": ["gru"], "GC4NB": ["comp4_nobal", "gru"]})
BIG_ARMS = {"TA0": BIG, "TC4NB": {**BIG, "experts.width": 64}, "GA0": BIG, "GC4NB": {**BIG, "experts.width": 64}}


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


@torch.no_grad()
def winners(run, stage: str) -> np.ndarray:
    """The expert with the lowest score of the ROUTER's criterion on every row of the stage (uses the labels: a diagnostic
    of what the experts learned, never a model output)."""
    run.table(stage)
    model, tc = run.trainer.model.eval(), run.trainer.targets_cfg
    k = head_spec("nig_regression", "close").output_keys
    true_key = next(c["true_key"] for c in tc.values() if c["output_keys"].get("mu") == k["mu"])
    x, y, out = run.x[stage], run.y[stage][true_key], []
    for i in range(0, len(x), 4096):
        flow = model.forward_flow(x[i:i + 4096].to(run.device))
        raw = {v: flow.get(v, "comp_e5") for st in model._output_stages for v in st.writes}
        n, e = len(raw[k["mu"]]) // model.router.n_routed, model.router.n_routed
        mu, nu, al, be = (raw[k[r]].reshape(n, e) for r in ("mu", "nu", "alpha", "beta"))
        yy = y[i:i + 4096].reshape(n, 1).to(run.device)
        out.append(model.router.criterion(yy - mu, nu, al, be, yy).argmin(-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def close_nll(run, stage: str) -> dict:
    """Mean close-head NIG NLL on the stage: the model's own output (router pick for experts) and, for experts, every
    expert used alone and the oracle winner (labels used: a diagnostic)."""
    from nig_timenet_torch.model.modular.competition import nig_nll_rows
    run.table(stage)
    model, tc = run.trainer.model.eval(), run.trainer.targets_cfg
    k = head_spec("nig_regression", "close").output_keys
    true_key = next(c["true_key"] for c in tc.values() if c["output_keys"].get("mu") == k["mu"])
    x, y = run.x[stage], run.y[stage][true_key]
    comp = bool(getattr(model, "_competitive", False))
    own, per, tot = [], [], 0
    for i in range(0, len(x), 4096):
        yy = y[i:i + 4096].to(run.device)
        flow = model.forward_flow(x[i:i + 4096].to(run.device))
        raw = {v: flow.get(v, "comp_e5") for st in model._output_stages for v in st.writes}
        e = model.router.n_routed if comp else 1
        n = len(raw[k["mu"]]) // e
        mu, nu, al, be = (raw[k[r]].reshape(n, e) for r in ("mu", "nu", "alpha", "beta"))
        nll = nig_nll_rows(yy.reshape(n, 1) - mu, nu, al, be)                 # (n, e)
        per.append(nll.cpu())
        if comp:
            pick = flow.get("gates", "comp_e5").argmax(-1)
            own.append(nll[torch.arange(n), pick].cpu())
        else:
            own.append(nll[:, 0].cpu())
    per, own = torch.cat(per), torch.cat(own)
    out = {"own": float(own.mean()), "median_own": float(own.median())}
    if comp:
        out["per_expert"] = [float(v) for v in per.mean(0)]
        out["oracle_winner"] = float(per.min(1).values.mean())
    return out


def one_run(art: Path, out: Path, arm: str, seed: int, epochs: int, last: bool = False) -> dict:
    s = RunSettings(run_dir=str(out / f"{arm}-s{seed}"), data=LoaderSettings(name=str(art), local_dir=""))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = updated(s, {"train.epochs": epochs, "train.device": dev, "split.cross_section": True, "train.seed": seed,
                    "train.cross_section_loss": "rank_ic", "train.selection_metric": "val_rank_ic_reg",
                    "train.early_stop.patience": 99 if last else 3, "train.early_stop.restore_best_weights": not last,
                    "evaluation.battery.enabled": False,
                    "model": ModelSettings("modular", {"preset": BASE + ARMS[arm],
                                                       **({"overrides": BIG_ARMS[arm]} if arm in BIG_ARMS else {})})})
    if arm in BIG_ARMS:          # as the real runs: lr 5e-5, batch 512, patience = epochs (best weights still restored)
        s = updated(s, {"train.lr": 5e-5, "train.batch_size": 512, "train.early_stop.patience": epochs})
    t0 = time.time()
    run = steps.run_all(s, out / f"{arm}-s{seed}-out")
    tab = run.table("test")
    reading = group_reading(tab, run.dataset, run.idx["test"], "oracle_regime_id")
    regime = np.asarray(run.dataset["oracle_regime_id"])[run.idx["test"]]
    mu = tab[head_spec("nig_regression", "close").output_keys["mu"]].to_numpy()
    rec = {"arm": arm + ("-last" if last else ""), "seed": seed, "epochs_done": run.result.epochs_done, "best_epoch": run.result.best_epoch,
           "minutes": round((time.time() - t0) / 60, 1),
           "ratio": {g: reading[g]["ratio"] for g in reading}, "ic": {g: reading[g]["model_rank_ic"] for g in reading},
           "oracle_ic": {g: reading[g]["oracle_rank_ic"] for g in reading}, "up_share": float((mu > 0).mean()),
           "history": [{k: h[k] for k in h if k in ("epoch", "train_raw_loss", "val_raw_loss", "selection_metric")}
                       for h in run.result.history]}
    rec["close_nll"] = {st: close_nll(run, st) for st in ("val", "test")}
    if [p for p in ARMS[arm] if p != "gru"]:       # an expert arm (the GRU preset alone is not)
        pick = chosen_experts(run, "test")
        rec["expert_share_test"] = [float((pick == e).mean()) for e in range(int(pick.max()) + 1)]
        rec["mi_test_regime"] = mutual_information(pick, regime)
        rec["mi_by_regime"] = {str(g): [float((pick[regime == g] == e).mean()) for e in range(int(pick.max()) + 1)]
                               for g in np.unique(regime)}
        rec["router_stats"] = run.trainer.model.router_stats()
        for stage in ("val", "test"):
            run.table(stage)
            pick, win = chosen_experts(run, stage), winners(run, stage)
            reg = np.asarray(run.dataset["oracle_regime_id"])[run.idx[stage]]
            rec[f"diag_{stage}"] = {
                "mi_winner_regime": mutual_information(win, reg), "mi_pick_regime": mutual_information(pick, reg),
                "agree": float((pick == win).mean()),
                "winner_share_by_regime": {str(g): [float((win[reg == g] == e).mean()) for e in range(int(win.max()) + 1)]
                                           for g in np.unique(reg)},
                "pick_share_by_regime": {str(g): [float((pick[reg == g] == e).mean()) for e in range(int(pick.max()) + 1)]
                                         for g in np.unique(reg)}}
    return rec


def main() -> None:
    out, arms, seeds = Path(sys.argv[1]), sys.argv[2].split(","), [int(v) for v in sys.argv[3].split(",")]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    last = len(sys.argv) > 5 and sys.argv[5] == "last"      # all epochs, the LAST epoch's weights (no best restore)
    out.mkdir(parents=True, exist_ok=True)
    art = out / "e5.dataset"
    if not art.exists():
        write_regime_synthetic(art, RegimeSyntheticSettings(seed=1), source_commit="0" * 40)
    for seed in seeds:                                   # seeds are the outer loop: a cut job keeps a full seed
        for arm in arms:
            rec = one_run(art, out, arm, seed, epochs, last)
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec[k] for k in ("arm", "seed", "ratio", "up_share", "minutes")}), flush=True)


if __name__ == "__main__":
    main()
