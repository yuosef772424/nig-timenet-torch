"""FLIPDECOMP (PREREGISTERED.md round 5): train the decomposed model end to end on the rolling walk-forward.
Usage (Colab): python flip_decomp.py JOB_JSON ARM OUT FOLD_IDS SEEDS
  ARM P = the plain model (the job as it is); ARM D = the same model wrapped so that its close mean is
  odd(x) + xs_even(x): odd = (mu(x) - mu(mirror x)) / 2 (changes sign with the chart, no lean by construction),
  even = (mu(x) + mu(mirror x)) / 2 minus its timestamp mean (mirror-invariant ranking, e.g. volatility, no market
  level). The evidence outputs are the mean of the chart's and the mirror's (mirror-invariant uncertainty).
  ARM G (RANKTARGET, balance-collapse PREREGISTERED.md 'RANKTARGET') = the plain model trained on a symmetric label:
  the TRAIN and VAL close label replaced by its normal score inside the timestamp, Phi^-1((rank - 0.5) / n), times
  the pooled sd of the TRAIN label (same units; no skew, no level, no per-timestamp dispersion by construction).
  ARM T (FLIPTWIN, flip PREREGISTERED.md round 6) = arm D with the even part on its OWN network: odd from the model
  g, even = (h(x) + h(mirror x)) / 2 minus its timestamp mean, h a copy of g made after the fit of the scalers (its
  parameters join the optimizer); the evidence outputs are the mean of the four passes.
  FOLD_IDS / SEEDS: comma lists (one process per share; the job's own workers / stacking are not used, so P and D
  run the same code path and the same seed gives the same init and batch order).
Writes OUT/fold_<f>_seed_<s>/ as the rolling run does, plus OUT/decomp.jsonl: per fold x seed, the TEST reading of
the official mean and of its parts (plain inner mean, odd, xs_even, odd + xs_even), each with IC, lean (share of
mu > 0 minus the label's share up), calibration slope and the top-minus-bottom quintile gross."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.core.schema import LAST_COLUMNS
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.trainer import fit_state, identity
from nig_timenet_torch.trainer.channel_batches import fit_inputs
from nig_timenet_torch.trainer.groups import row_groups
from nig_timenet_torch.workflow import flat_run, rolling_run
from nig_timenet_torch.workflow import run as steps

sys.path.insert(0, str(Path(__file__).parent))
from flip_real import mirror_fn  # noqa: E402  (the mirror of flip-001 / flip-002: same features, same rule)

MU = head_spec("nig_regression", "close").output_keys["mu"]
ARMS = ("P", "D", "G", "T")
WRAPPED = (ARMS[1], ARMS[3])   # the arms whose model is wrapped (D, T)
CLOSE_REG, CLOSE_CLASS = "y_close_reg", "y_close_class"


def _group_demean(v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """v minus its group mean (rows of one timestamp share a group id)."""
    _, inv = torch.unique(g, return_inverse=True)
    flat = v.reshape(len(v), -1)
    sums = torch.zeros(int(inv.max()) + 1, flat.shape[1], dtype=flat.dtype, device=flat.device)
    sums.index_add_(0, inv, flat)
    cnt = torch.bincount(inv, minlength=len(sums)).to(flat.dtype).unsqueeze(1)
    return (flat - (sums / cnt)[inv]).reshape(v.shape)


class Decomp(nn.Module):
    """odd + xs-demeaned even close mean of ``inner``; every other output = the chart's and mirror's mean."""

    def __init__(self, inner: nn.Module, mirror):
        super().__init__()
        self.inner = inner
        self._mirror = mirror

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)

    def forward(self, x):
        o, om = self.inner(x), self.inner(self._mirror(x))
        out = {k: (v + om[k]) / 2 for k, v in o.items()}
        odd, even = (o[MU] - om[MU]) / 2, (o[MU] + om[MU]) / 2
        out[MU] = odd + _group_demean(even, row_groups(x))
        return out


def gauss_rank(y: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """The normal score of y inside each timestamp (a one-row timestamp scores 0)."""
    from scipy.stats import norm
    f = pd.DataFrame({"y": y, "t": ts})
    g = f.groupby("t")["y"]
    return np.asarray(norm.ppf(((g.rank(method="average") - 0.5) / g.transform("size")).to_numpy()))


def _gauss_labels(run) -> None:
    sd = float(run.y["train"][CLOSE_REG].double().std())
    for stage in ("train", "val"):
        y = run.y[stage]
        z = gauss_rank(y[CLOSE_REG].double().numpy(), np.asarray(run.times_of(stage))) * sd
        y[CLOSE_REG] = torch.as_tensor(z, dtype=y[CLOSE_REG].dtype)
        y[CLOSE_CLASS] = torch.as_tensor(z > 0, dtype=y[CLOSE_CLASS].dtype)


class Twin(Decomp):
    """odd part of ``inner`` + xs-demeaned even part of its own network ``even_net``."""

    def __init__(self, inner: nn.Module, even_net: nn.Module, mirror):
        super().__init__(inner, mirror)
        self.even_net = even_net

    def forward(self, x):
        xm = self._mirror(x)
        og, ogm, oh, ohm = self.inner(x), self.inner(xm), self.even_net(x), self.even_net(xm)
        out = {k: (v + ogm[k] + oh[k] + ohm[k]) / 4 for k, v in og.items()}
        out[MU] = (og[MU] - ogm[MU]) / 2 + _group_demean((oh[MU] + ohm[MU]) / 2, row_groups(x))
        return out


def _wrap_train_fold(arm: str):
    plain = rolling_run._train_fold

    def train_fold(run, fold, rolling, on_epoch, deadline):
        if arm not in WRAPPED:
            if arm == ARMS[2]:
                _gauss_labels(run)
            return plain(run, fold, rolling, on_epoch, deadline)
        steps.build(run)
        mirror, centre = mirror_fn(list(run.dataset["feature_order"]), fit_inputs(run.x["train"]))
        if arm == ARMS[3]:
            h = copy.deepcopy(run.trainer.model)
            run.trainer.optimizer.add_param_group({"params": list(h.parameters())})
            run.trainer.model = Twin(run.trainer.model, h, mirror)
        else:
            run.trainer.model = Decomp(run.trainer.model, mirror)
        run.extra["mirror_centres"] = centre
        run.ident = rolling_run._fold_identity(run.ident, fold, rolling)
        run.extra["trained_on_fold"] = fold.index
        steps.fit(run, on_epoch=on_epoch, deadline=deadline)
    return train_fold


def _predict(run, model, x) -> tuple[np.ndarray, np.ndarray]:
    keep = run.trainer.model
    run.trainer.model = model
    try:
        tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx["test"], x, run.ident, run.device,
                                     stage="test", train_end=run.bounds[0], chunk=run.settings.evaluation.chunk,
                                     fold=run.fold)
    finally:
        run.trainer.model = keep
    return tab[MU].to_numpy(np.float64), pd.DatetimeIndex(tab["timestamp"]).asi8


def _read(mu, ret, label, ts) -> dict:
    f = pd.DataFrame({"r": ret, "m": mu, "t": ts})
    f["q"] = f.groupby("t")["m"].rank(pct=True)
    gross = f.groupby("t").apply(lambda d: d.loc[d.q > 0.8, "r"].mean() - d.loc[d.q <= 0.2, "r"].mean()).dropna()
    return {"ic": float(metrics.rank_ic(ret, mu, ts)), "lean": float((mu > 0).mean() - (label > 0).mean()),
            "slope": metrics.calibration_slope(label, mu, ts), "ls_gross": float(gross.mean())}


def _xs(v: np.ndarray, ts: np.ndarray) -> np.ndarray:
    return v - pd.Series(v).groupby(ts).transform("mean").to_numpy()


def on_fold_reader(arm: str, out: Path):
    def on_fold(run, row):
        x, _ = run.inputs_of("test")
        model = run.trainer.model
        inner = model.inner if isinstance(model, Decomp) else model
        mirror = model._mirror if isinstance(model, Decomp) else mirror_fn(
            list(run.dataset["feature_order"]), fit_inputs(run.x["train"]))[0]
        mu_off, ts = _predict(run, model, x)
        mu, _ = _predict(run, inner, x)
        mu_m, _ = _predict(run, inner, mirror(x))
        lc = np.asarray(run.dataset["last_candles"])[np.asarray(run.idx["test"])]
        ret = lc[:, LAST_COLUMNS.index("future_close")] / lc[:, LAST_COLUMNS.index("last_close")] - 1.0
        label = ret - pd.Series(ret).groupby(ts).transform("median").to_numpy()
        odd, even = (mu - mu_m) / 2, (mu + mu_m) / 2
        rec = {"arm": arm, "fold": run.fold, "seed": run.settings.train.seed,
               "best_epoch": run.result.best_epoch, "official": _read(mu_off, ret, label, ts),
               "inner_plain": _read(mu, ret, label, ts), "odd": _read(odd, ret, label, ts),
               "even_xs": _read(_xs(even, ts), ret, label, ts),
               "odd_plus_xs_even": _read(odd + _xs(even, ts), ret, label, ts),
               "mirror_agreement": float(np.corrcoef(mu, -mu_m)[0, 1])}
        if isinstance(model, Twin):     # T: the even part of its own network
            eh, _ = _predict(run, model.even_net, x)
            ehm, _ = _predict(run, model.even_net, mirror(x))
            rec["even_net_xs"] = _read(_xs((eh + ehm) / 2, ts), ret, label, ts)
        print(json.dumps(rec), flush=True)
        with open(out / "decomp.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    return on_fold


def main() -> None:
    job, arm, out = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], Path(sys.argv[3])
    if arm not in ARMS:
        raise ValueError(f"ARM must be one of {ARMS}, not {arm!r}")
    folds, seeds = ([int(v) for v in a.split(",")] for a in sys.argv[4:6])
    cfg_dict = dict(job["config"])
    cfg_dict["rolling"] = {**cfg_dict["rolling"], "seeds": seeds, "stack_seeds": False, "fold_ids": folds}
    cfg_dict.update({"workers": 1, "run_dir": str(out / "ckpt")})
    cfg = from_dict(rolling_job.RollingConfig, cfg_dict)
    out.mkdir(parents=True, exist_ok=True)
    rolling_run._train_fold = _wrap_train_fold(arm)
    # a resume after a runtime loss: the checkpoints of one study carry the commit read when each fold started (audit
    # commits landed in between); every other identity field (settings, seed, data) is still checked
    fit_state.check_resume = lambda saved, current, allow_changes=("epochs",): identity.check_resume(
        saved, current, allow_changes=(*allow_changes, "code_sha"))
    rolling_run.run_rolling(rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg), out,
                            ckpt_root=cfg.run_dir, on_fold=on_fold_reader(arm, out))


if __name__ == "__main__":
    main()
