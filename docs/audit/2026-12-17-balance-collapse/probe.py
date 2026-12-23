"""Direction lean and mean collapse, epoch by epoch from the initialisation, on E5 (see PREREGISTERED.md).
Usage: python probe.py OUT_DIR ARM[,ARM...] SEED[,SEED...] [EPOCHS] [ENV: e5 (default), e4, or the absolute path of a
real artifact / slice: no oracle, so `slope`, `corr` and `disp` are then against the realised label]
One JSON line per (arm, seed) in OUT_DIR/results.jsonl; ``trace`` holds one row per epoch, epoch 0 = the initial
weights before any step."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.core.schema import reg_label_key
from nig_timenet_torch.data.targets import price_columns
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.data_io.synthetic import oracle_keys
from nig_timenet_torch.data_io.synthetic_panel import PanelSyntheticSettings, write_panel_synthetic
from nig_timenet_torch.data_io.synthetic_regime import RegimeSyntheticSettings, write_regime_synthetic
from nig_timenet_torch.model.architectures import ModelSettings
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.settings import RunSettings

BASE = ["small", "relative", "market"]
#: the real-data model of rounds 4b / 5 (competitive-experts comp_e5.py BIG) and its trainer settings
BIG = {"stem.d_model": 128, "trunk.n_layers": 4, "trunk.n_heads": 8, "trunk.ffn_mult": 4, "towers.mean.width": 64,
       "towers.uncertainty.width": 64, "towers.confidence.width": 64, "towers.classification.width": 64,
       "heads.ordered_means": False}
BIG_RUN = {"train.lr": 5e-5, "train.batch_size": 512}
ZERO = {"heads.mean_init": "zero"}
#: arm -> (model presets added to BASE, model overrides, run-setting overrides)
ARMS = {
    "A0": ([], {}, {}),
    "Z": ([], ZERO, {}),
    "R": ([], {}, {"split.target_mode": "relative"}),
    "ZR": ([], ZERO, {"split.target_mode": "relative"}),
    "ZRD": ([], {**ZERO, "towers.mean.dropout": 0.0}, {"split.target_mode": "relative"}),
    "ZRB": ([], ZERO, {"split.target_mode": "relative", "train.beta_nll": 1.0, "train.beta_nll_normalize": True}),
    "ZV": ([], ZERO, {"split.target_mode": "volnorm+relative"}),
    "ZVB": ([], ZERO, {"split.target_mode": "volnorm+relative", "train.beta_nll": 1.0,
                       "train.beta_nll_normalize": True}),
    "ZRS": ([], {**ZERO, "heads.mean_scale": "own_sd"}, {"split.target_mode": "relative"}),
    "RS": ([], {"heads.mean_scale": "own_sd"}, {"split.target_mode": "relative"}),
    "ZS": ([], {**ZERO, "heads.mean_scale": "own_sd"}, {}),
    # real data (ENV = an artifact path): the GRU of the real rounds (competitive-experts real/gru_a0_e30.json) at
    # the R4 lr 3e-4, 8 epochs; BASE is then REAL_BASE and REAL_RUN is added to every arm
    "GA0": (["gru"], BIG, {}),
    "GR": (["gru"], BIG, {"split.target_mode": "relative"}),
    "GS": (["gru"], {**BIG, "heads.mean_scale": "own_sd"}, {}),
    "GRS": (["gru"], {**BIG, "heads.mean_scale": "own_sd"}, {"split.target_mode": "relative"}),
    # the same on the SMALL model (d_model 32, 2 GRU layers, towers 32; owner 2026-12-17: faster, more seeds)
    "SGA0": (["gru"], {}, {}),
    "SGR": (["gru"], {}, {"split.target_mode": "relative"}),
    "SGRS": (["gru"], {"heads.mean_scale": "own_sd"}, {"split.target_mode": "relative"}),
    "TA0": ([], BIG, BIG_RUN),
    "TZ": ([], {**BIG, **ZERO}, BIG_RUN),
    "TGA0": (["gru"], BIG, BIG_RUN),
}
REAL_BASE = ["relative"]
REAL_RUN = {"split.max_rows": 100000, "split.top_coins": 100, "data.input_timeframes": ("4h",),
            "train.batch_size": 512, "train.lr": 3e-4, "train.steps_per_execution": 32}
MU = head_spec("nig_regression", "close").output_keys["mu"]


def _demean(v: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """v minus its timestamp mean (the cross-section part)."""
    _, inv = np.unique(ts, return_inverse=True)
    m = np.bincount(inv, v) / np.bincount(inv)
    return v - m[inv]


def _slope(y: np.ndarray, x: np.ndarray) -> float:
    """OLS slope of y on x (> 1: x is under-dispersed against y's conditional mean, i.e. shrunk)."""
    x = x - x.mean()
    d = float((x * x).sum())
    return float((x * (y - y.mean())).sum() / d) if d > 0 else float("nan")


def _vn_scale(run, idx) -> np.ndarray:
    """Per row: return units per label unit (1 / reg_target_scale for the return modes; the window's iqr / last
    close for volnorm, whose label is not multiplied by the scale)."""
    ds = run.dataset
    if not (run.settings.split.target_mode or "").startswith("volnorm"):
        return np.full(len(idx), 1.0 / float(ds["reg_target_scale"]))
    P = price_columns(np.asarray(ds["last_candles"])[idx], np.asarray(ds["base_params"])[idx])
    return np.abs(P["bp_scale"]) / np.abs(P["last_close"])


def return_stats(run, idx, mu: np.ndarray, ts: np.ndarray) -> dict:
    """mu decoded to return units against the raw return label and the raw oracle (same numbers for return modes)."""
    ds = run.dataset
    m = mu * _vn_scale(run, idx)
    P = price_columns(np.asarray(ds["last_candles"])[idx], None)
    y = P["future_close"] / P["last_close"] - 1.0
    ora = (np.asarray(ds[oracle_keys("close")[0]], np.float64)[idx] / float(ds["reg_target_scale"])
           if oracle_keys("close")[0] in ds else y)
    m_c, ora_c = _demean(m, ts), _demean(ora, ts)
    return {"ret_ic": float(metrics.rank_ic(y, m, ts)), "ret_corr": float(np.corrcoef(m_c, ora_c)[0, 1]),
            "ret_slope": _slope(ora_c, m_c), "ret_disp": float(np.std(m_c) / np.std(ora_c))}


def oracle_mean(run, idx) -> np.ndarray:
    """The oracle close mean of the rows ``idx`` in the units of the run's label: return units as stored, divided by
    the row's window volatility (iqr / last close, the volnorm scale) when the target mode is volnorm."""
    ds = run.dataset
    if oracle_keys("close")[0] not in ds:      # real data: the realised label stands in (slope = calibration slope)
        return np.asarray(ds[reg_label_key("close")], np.float64)[idx]
    ora = np.asarray(ds[oracle_keys("close")[0]], np.float64)[idx]
    if (run.settings.split.target_mode or "").startswith("volnorm"):
        last = np.asarray(ds["last_candles"])[idx]
        P = price_columns(last, np.asarray(ds["base_params"])[idx])
        ora = ora / float(ds["reg_target_scale"]) / (np.abs(P["bp_scale"]) / np.abs(P["last_close"]))  # E4: scale 1
    return ora


def stats(run, stage: str) -> dict:
    """Lean and dispersion of the close mean on ``stage`` with the model's current weights."""
    if stage not in run.x:
        run.x[stage], run.y[stage] = run.inputs_of(stage)
    tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx[stage], run.x[stage], run.ident, run.device,
                                 stage=stage, train_end=run.bounds[0], chunk=run.settings.evaluation.chunk,
                                 fold=run.fold)
    idx = np.asarray(run.idx[stage])
    mu = tab[MU].to_numpy(np.float64)
    ora = oracle_mean(run, idx)
    y = np.asarray(run.dataset[reg_label_key("close")], np.float64)[idx]
    ts = tab["timestamp"].astype("int64").to_numpy()
    sd_y = float(np.std(y))
    mu_c, ora_c = _demean(mu, ts), _demean(ora, ts)
    return {"up": float((mu > 0).mean()), "up_true": float((y > 0).mean()), "up_oracle": float((ora > 0).mean()),
            "level": float(mu.mean() / sd_y), "level_true": float(y.mean() / sd_y),
            "level_oracle": float(ora.mean() / sd_y),
            # the market part of mu: its timestamp mean, against the oracle's
            "ts_mean_sd": float(np.std(mu - mu_c) / sd_y), "ts_mean_sd_oracle": float(np.std(ora - ora_c) / sd_y),
            # collapse: cross-section dispersion of mu against the oracle's, and the oracle-on-mu slope
            "disp": float(np.std(mu_c) / np.std(ora_c)), "slope": _slope(ora_c, mu_c),
            "corr": float(np.corrcoef(mu_c, ora_c)[0, 1]) if np.std(mu_c) > 0 else float("nan"),
            "ic": float(metrics.rank_ic(y, mu, ts)), "ic_oracle": float(metrics.rank_ic(y, ora, ts)),
            **(return_stats(run, idx, mu, ts) if np.std(mu) > 0 else {})}


def train_level(run) -> dict:
    """The TRAINING labels' mean and median in label sd units (the prior a level could be learned from)."""
    y = np.asarray(run.dataset[reg_label_key("close")], np.float64)[np.asarray(run.idx["train"])]
    return {"mean": float(y.mean() / y.std()), "median": float(np.median(y) / y.std()), "up": float((y > 0).mean())}


def _mean_fc(model):
    from nig_timenet_torch.model.modular.head_parts import MeanHead
    heads = [m for m in model.modules() if isinstance(m, MeanHead)]
    return heads[0].fc, heads[0].targets.index("close") if "close" in heads[0].targets else 0


def _features(run, stage: str):
    """The mean head's input z on every row of ``stage`` (eval mode) and the close mean, row order of the table."""
    fc, col = _mean_fc(run.trainer.model)
    zs = []
    hook = fc.register_forward_hook(lambda m, i, o: zs.append(i[0].detach().cpu()))
    try:
        if stage not in run.x:
            run.x[stage], run.y[stage] = run.inputs_of(stage)
        tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx[stage], run.x[stage], run.ident, run.device,
                                     stage=stage, train_end=run.bounds[0], chunk=run.settings.evaluation.chunk,
                                     fold=run.fold)
    finally:
        hook.remove()
    z = torch.cat(zs).numpy().astype(np.float64)
    if len(z) != len(tab):
        raise RuntimeError(f"captured {len(z)} feature rows for {len(tab)} table rows")
    return z, tab


def diagnose(run) -> dict:
    """Where the shrinkage sits (VAL): the oracle-on-mu slope by oracle-sd tercile, and the same slope after the
    mean head's last layer is refitted by least squares on the TRAIN rows' features (the trunk / tower unchanged)."""
    yk, sk = reg_label_key("close"), oracle_keys("close")[1]
    zt, tt = _features(run, "train")
    zv, tv = _features(run, "val")
    it, iv = np.asarray(run.idx["train"]), np.asarray(run.idx["val"])
    yt = np.asarray(run.dataset[yk], np.float64)[it]
    a = np.c_[zt, np.ones(len(zt))]
    coef = np.linalg.lstsq(a, yt, rcond=None)[0]
    refit = np.c_[zv, np.ones(len(zv))] @ coef
    ts = tv["timestamp"].astype("int64").to_numpy()
    ora = oracle_mean(run, iv)
    if sk in run.dataset:
        sd = np.asarray(run.dataset[sk], np.float64)[iv]
    else:                                    # real data: terciles of the model's own predictive sd
        keys = head_spec("nig_regression", "close").output_keys
        nu, al, be = (tv[keys[k]].to_numpy(np.float64) for k in ("nu", "alpha", "beta"))
        sd = np.sqrt(be * (1 + nu) / (nu * (al - 1)))
    mu = tv[MU].to_numpy(np.float64)
    mu_c, ora_c, re_c = _demean(mu, ts), _demean(ora, ts), _demean(refit, ts)
    edges = np.quantile(sd, [1 / 3, 2 / 3])
    terc = np.digitize(sd, edges)
    return {"slope": _slope(ora_c, mu_c), "slope_refit": _slope(ora_c, re_c),
            "disp": float(np.std(mu_c) / np.std(ora_c)), "disp_refit": float(np.std(re_c) / np.std(ora_c)),
            "corr_refit": float(np.corrcoef(re_c, ora_c)[0, 1]),
            "slope_by_sd_tercile": [_slope(ora_c[terc == k], mu_c[terc == k]) for k in range(3)],
            "disp_by_sd_tercile": [float(np.std(mu_c[terc == k]) / np.std(ora_c[terc == k])) for k in range(3)]}


def one_run(art: Path, out: Path, arm: str, seed: int, epochs: int, real: bool = False) -> dict:
    presets, model_over, run_over = ARMS[arm]
    base = REAL_BASE if real else BASE
    run_over = {**REAL_RUN, **run_over} if real else run_over
    s = RunSettings(run_dir=str(out / f"{arm}-s{seed}"), data=LoaderSettings(name=str(art), local_dir=""))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = updated(s, {"train.epochs": epochs, "train.device": dev, "split.cross_section": True, "train.seed": seed,
                    "train.cross_section_loss": "rank_ic", "train.selection_metric": "val_rank_ic_reg",
                    "train.early_stop.patience": 99, "train.early_stop.restore_best_weights": False,
                    "evaluation.battery.enabled": False,
                    "model": ModelSettings("modular", {"preset": base + presets,
                                                       **({"overrides": model_over} if model_over else {})}),
                    **run_over})
    t0 = time.time()
    run = steps.build(steps.prepare(s, out / f"{arm}-s{seed}-out"))
    trace = [{"epoch": 0, **stats(run, "val"), "train_level": train_level(run)}]

    def probe(row: dict) -> None:
        rec = {"epoch": len(trace), **stats(run, "val"),
               "val_sel": row.get("val_selection_metric"), "train_loss": row.get("train_raw_loss")}
        trace.append(rec)
        print(json.dumps({"arm": arm, "seed": seed, **{k: round(v, 4) if isinstance(v, float) else v
                                                          for k, v in rec.items()}}), flush=True)

    print(json.dumps({"arm": arm, "seed": seed, **trace[0]}), flush=True)
    steps.fit(run, on_epoch=probe)
    return {"arm": arm, "seed": seed, "minutes": round((time.time() - t0) / 60, 1), "trace": trace,
            "test_last": stats(run, "test"), "diag_val": diagnose(run)}


def main() -> None:
    out, arms, seeds = Path(sys.argv[1]), sys.argv[2].split(","), [int(v) for v in sys.argv[3].split(",")]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    env = sys.argv[5] if len(sys.argv) > 5 else "e5"
    out.mkdir(parents=True, exist_ok=True)
    art = out / f"{env}.dataset"
    if env.startswith("/"):                  # a real contract artifact (or slice) given by its path
        art = Path(env)
    elif not art.exists() and env == "e5":
        write_regime_synthetic(art, RegimeSyntheticSettings(seed=1), source_commit="0" * 40)
    elif not art.exists():
        write_panel_synthetic(art, PanelSyntheticSettings(seed=1), source_commit="0" * 40)
    for seed in seeds:
        for arm in arms:
            rec = one_run(art, out, arm, seed, epochs, real=env.startswith("/"))
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
