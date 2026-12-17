"""Flip the chart on the REAL 4 h artifact (PREREGISTERED.md in this folder). Usage (Colab):
python flip_real.py ARTIFACT OUT_DIR SEED[,SEED...] [EPOCHS] [ARM: A | R]

Trains the small modular model once per seed (no change to training; A = absolute label, R = relative label), then
reads TEST with the close mean of the window, of its mirror, and the symmetrised mean (mu(x) - mu(mirror x)) / 2.
The mirror of the artifact's 18 features (`feature_order`) is approximate: DMP_14 <-> DMN_14 swapped; the signed ones
(REFLECT) reflected around their TRAIN median, x' = 2 m - x; the others (volatility, volume, correlation, beta) kept."""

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
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.settings import RunSettings

MU = head_spec("nig_regression", "close").output_keys["mu"]
#: arm -> run-setting overrides (round 3, owner 2026-12-17: the loss's softening of large moves, harder or softer)
ARM_SETTINGS = {
    "A": {},
    "R": {"split.target_mode": "relative"},
    # harder on large moves: beta-NLL 1 undoes the NIG's 1 / variance down-weighting of the volatile rows
    "RB": {"split.target_mode": "relative", "train.beta_nll": 1.0, "train.beta_nll_normalize": True},
    # softer: the relative label clipped at +-5 % (a large move counts as at most 5 %)
    "RC": {"split.target_mode": "relative", "split.target_clip": 0.05},
}
REFLECT = ("close", "RSI_14", "MFI_14", "POS_50", "SUPERT_STRETCH_10", "MKT_BREADTH_24", "MOM_ORTH_NATR")
SWAP = ("DMP_14", "DMN_14")


def mirror_fn(features: list[str], x_train: torch.Tensor):
    """The mirror of windows whose first len(features) channels are ``features`` (a later channel, the timestamp id,
    is kept); centres = the TRAIN median of each reflected feature over every bar."""
    idx = {f: i for i, f in enumerate(features)}
    missing = [f for f in (*REFLECT, *SWAP) if f not in idx]
    if missing:
        raise KeyError(f"the artifact has no features {missing}")
    flat = x_train[..., :len(features)].reshape(-1, len(features))
    take = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:2_000_000]]
    centre = {f: float(take[:, idx[f]].median()) for f in REFLECT}

    def mirror(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        for f in REFLECT:
            out[..., idx[f]] = 2.0 * centre[f] - x[..., idx[f]]
        a, b = idx[SWAP[0]], idx[SWAP[1]]
        out[..., a], out[..., b] = x[..., b], x[..., a]
        return out
    return mirror, centre


def predict(run, x):
    tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx["test"], x, run.ident, run.device, stage="test",
                                 train_end=run.bounds[0], chunk=run.settings.evaluation.chunk, fold=run.fold)
    return tab[MU].to_numpy(np.float64), pd.DatetimeIndex(tab["timestamp"]).asi8


def _xs_demean(v: np.ndarray, ts: np.ndarray) -> np.ndarray:
    return v - pd.Series(v).groupby(ts).transform("mean").to_numpy()


def read(mu, ret, label, ts) -> dict:
    f = pd.DataFrame({"r": ret, "m": mu, "t": ts})
    f["q"] = f.groupby("t")["m"].rank(pct=True)
    g = f.groupby("t")
    gross = g.apply(lambda d: d.loc[d.q > 0.8, "r"].mean() - d.loc[d.q <= 0.2, "r"].mean()).dropna()
    return {"up": float((mu > 0).mean()), "label_up": float((label > 0).mean()),
            "ic": float(metrics.rank_ic(ret, mu, ts)), "slope": metrics.calibration_slope(label, mu, ts),
            "ls_gross": float(gross.mean())}


def main() -> None:
    art, out = sys.argv[1], Path(sys.argv[2])
    seeds = [int(v) for v in sys.argv[3].split(",")]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    arm = sys.argv[5] if len(sys.argv) > 5 else "A"
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        s = RunSettings(run_dir=str(out / f"{arm}-s{seed}"), data=LoaderSettings(name=art, local_dir=""))
        s = updated(s, {"train.epochs": epochs, "train.device": "cuda" if torch.cuda.is_available() else "cpu",
                        "split.cross_section": True, "train.seed": seed, "train.cross_section_loss": "rank_ic",
                        "train.selection_metric": "val_rank_ic_reg", "train.early_stop.patience": 3,
                        "evaluation.battery.enabled": False, "split.max_rows": 100000, "split.top_coins": 100,
                        "data.input_timeframes": ("4h",), "train.batch_size": 512, "train.lr": 3e-4,
                        **ARM_SETTINGS[arm],
                        "model": ModelSettings("modular", {"preset": ["relative"]})})
        run = steps.build(steps.prepare(s, out / f"{arm}-s{seed}-out"))
        steps.fit(run)
        mirror, centre = mirror_fn(list(run.dataset["feature_order"]), run.x["train"])
        run.x["test"], run.y["test"] = run.inputs_of("test")
        idx = np.asarray(run.idx["test"])
        lc = np.asarray(run.dataset["last_candles"])[idx]
        ret = lc[:, LAST_COLUMNS.index("future_close")] / lc[:, LAST_COLUMNS.index("last_close")] - 1.0
        mu, ts = predict(run, run.x["test"])
        mu_m, _ = predict(run, mirror(run.x["test"]))
        label = ret - pd.Series(ret).groupby(ts).transform("median").to_numpy() if arm != "A" else ret
        rec = {"arm": arm, "seed": seed, "best_epoch": run.result.best_epoch, "centres": centre,
               "plain": read(mu, ret, label, ts), "mirror_negated": read(-mu_m, ret, label, ts),
               "symmetrised": read((mu - mu_m) / 2, ret, label, ts),
               # round 4: the odd part (antisymmetric, no level) plus the EVEN part (mirror-invariant: volatility)
               # demeaned inside the timestamp, so the even part ranks coins but carries no market level
               "odd_plus_xs_even": read((mu - mu_m) / 2 + _xs_demean((mu + mu_m) / 2, ts), ret, label, ts),
               "even_xs": read(_xs_demean((mu + mu_m) / 2, ts), ret, label, ts),
               "mirror_agreement": float(np.corrcoef(mu, -mu_m)[0, 1])}
        print(json.dumps(rec), flush=True)
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
