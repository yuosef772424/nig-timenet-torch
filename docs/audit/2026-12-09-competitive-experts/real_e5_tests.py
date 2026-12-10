"""The E5 tests applied to a model trained on the real panel (round 8). Usage (on Colab, from the worktree of the run):
python real_e5_tests.py CONFIG.json TRAIN_DIR_COPY OUT_JSONL LABEL

Re-opens the fold-0 checkpoints of a finished rolling run (no training: the epoch counter is at its end, the best-epoch
weights are restored) and, through ``run_rolling``'s ``on_fold`` hook, runs what ``comp_e5.py`` reads on E5, with the
ex-post proxy regimes of the real panel in place of E5's planted ``oracle_regime_id`` (the real panel has none):
  market direction = sign of the cross-sectional mean of the realised close return at the timestamp (2 groups),
  cross-sectional dispersion = tercile of the cross-sectional std of the realised close return (3 groups).
Both are known only after the fact, like the oracle id: a diagnostic, never a model input. The oracle ratio of E5
(model IC / oracle IC) cannot be formed on real data, so the per-group model rank IC is reported instead."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.core.schema import reg_label_key
from nig_timenet_torch.colab import contract
from nig_timenet_torch.jobs.rolling import RollingConfig, rolling_settings, run_settings
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow import rolling_run

HERE = Path(__file__).resolve().parent


def _load_comp_e5():
    spec = importlib.util.spec_from_file_location("comp_e5_r8", HERE / "comp_e5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def proxy_regimes(run, stage: str) -> dict:
    """{name: per-row integer group} of the stage's rows (table order), from the realised close returns."""
    tab = run.table(stage)
    ts = pd.DatetimeIndex(tab["timestamp"]).asi8
    y = np.asarray(run.dataset[reg_label_key("close")], np.float64)[np.asarray(run.idx[stage])]
    df = pd.DataFrame({"ts": ts, "y": y})
    g = df.groupby("ts")["y"]
    per_ts = pd.DataFrame({"mean": g.mean(), "std": g.std()})
    per_ts["dir"] = (per_ts["mean"] > 0).astype(int)
    per_ts["disp"] = pd.qcut(per_ts["std"].rank(method="first"), 3, labels=False)
    m = df["ts"].map(per_ts["dir"]).to_numpy()
    d = df["ts"].map(per_ts["disp"]).to_numpy()
    return {"mkt_dir": m.astype(int), "xs_disp": d.astype(int)}


def group_ic(run, stage: str, groups: dict) -> dict:
    tab = run.table(stage)
    ts = pd.DatetimeIndex(tab["timestamp"]).asi8
    y = np.asarray(run.dataset[reg_label_key("close")], np.float64)[np.asarray(run.idx[stage])]
    mu = tab[head_spec("nig_regression", "close").output_keys["mu"]].to_numpy(np.float64)
    out = {"pooled": float(metrics.rank_ic(y, mu, ts))}
    for name, grp in groups.items():
        out[name] = {str(v): {"rows": int((grp == v).sum()),
                              "model_rank_ic": float(metrics.rank_ic(y[grp == v], mu[grp == v], ts[grp == v]))}
                     for v in np.unique(grp)}
    return out


def diagnose(run, row, ce, label: str) -> dict:
    rec = {"label": label, "fold": row["fold"], "seed": row["seed"], "best_epoch": row["best_epoch"],
           "epochs_done": row["epochs_done"]}
    hist = run.result.history
    if hist:
        b = next((h for h in hist if h.get("epoch") == run.result.best_epoch), hist[-1])
        rec["gap_best_epoch"] = {k: b.get(k) for k in ("train_raw_loss", "val_raw_loss")}
        rec["gap_last_epoch"] = {k: hist[-1].get(k) for k in ("train_raw_loss", "val_raw_loss")}
    comp = bool(getattr(run.trainer.model, "_competitive", False))
    rec["competitive"] = comp
    rec["close_nll"] = {st: ce.close_nll(run, st) for st in ("val", "test")}
    reg = {st: proxy_regimes(run, st) for st in ("val", "test")}
    rec["ic_by_proxy_regime"] = {st: group_ic(run, st, reg[st]) for st in ("val", "test")}
    mu = run.table("test")[head_spec("nig_regression", "close").output_keys["mu"]].to_numpy()
    rec["up_share_test"] = float((mu > 0).mean())
    if comp:
        rec["router_stats"] = row.get("router_stats")
        for st in ("val", "test"):
            pick, win = ce.chosen_experts(run, st), ce.winners(run, st)
            n_e = max(int(pick.max()), int(win.max())) + 1
            rec[f"diag_{st}"] = {
                "expert_share_pick": [float((pick == e).mean()) for e in range(n_e)],
                "expert_share_winner": [float((win == e).mean()) for e in range(n_e)],
                "agree": float((pick == win).mean()),
                **{f"mi_winner_{k}": ce.mutual_information(win, v) for k, v in reg[st].items()},
                **{f"mi_pick_{k}": ce.mutual_information(pick, v) for k, v in reg[st].items()},
                "pick_share_by_regime": {k: {str(g): [float((pick[v == g] == e).mean()) for e in range(n_e)]
                                             for g in np.unique(v)} for k, v in reg[st].items()}}
    elif getattr(run.trainer.model, "router", None) is not None:      # routed, not competitive (fixed_regime, H12)
        rec["router_stats"] = row.get("router_stats")
        for st in ("val", "test"):
            pick = ce.chosen_experts(run, st)
            np.save(Path(sys.argv[3]).parent / f"{label}_pick_{st}_s{row['seed']}.npy", pick)   # for the same-bin A0 reading
            tab = run.table(st)
            ts = pd.DatetimeIndex(tab["timestamp"]).asi8
            y = np.asarray(run.dataset[reg_label_key("close")], np.float64)[np.asarray(run.idx[st])]
            mu_ = tab[head_spec("nig_regression", "close").output_keys["mu"]].to_numpy(np.float64)
            rec[f"routed_{st}"] = {str(e): {"share": float((pick == e).mean()),
                                            "model_rank_ic": float(metrics.rank_ic(y[pick == e], mu_[pick == e], ts[pick == e]))}
                                   for e in range(int(pick.max()) + 1)}
    return rec


def main() -> None:
    config_path, train_dir, out_jsonl, label = sys.argv[1:5]
    config = json.loads(Path(config_path).read_text())
    config["run_dir"] = train_dir
    config["rolling"]["max_folds"] = 1
    cfg = from_dict(RollingConfig, config)
    ce = _load_comp_e5()
    out = Path(out_jsonl).parent / f"{label}-out"

    def hook(run, row):
        rec = diagnose(run, row, ce, label)
        with open(out_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(label, row["seed"], "done", flush=True)

    t0 = time.monotonic()
    rolling_run.run_rolling(run_settings(cfg, contract.code_sha()), rolling_settings(cfg), out, on_fold=hook,
                            ckpt_root=cfg.run_dir)
    print(label, "minutes", round((time.monotonic() - t0) / 60, 1))


if __name__ == "__main__":
    main()
