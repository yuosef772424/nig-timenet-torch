"""Read VAL and TEST after EVERY epoch of one training (owner 2026-12-06: "test the model after each epoch: the
signal is there early and the model loses it over the epochs").

Usage: python -m tools.epoch_probe JOB_OR_CONFIG.json --seed S --out DIR [--epochs N] [--artifact PATH]
Trains fold 0 of a rolling job config (early stop off), and after each epoch predicts VAL and TEST (the EMA copy
when ``train.ema_decay`` is set) and writes ``DIR/epoch_probe_seed<S>.json``: close rank IC, long share, mean and sd
of mu, the per-timestamp market lean (corr of the mean mu with the market's move), and the top 1 % / 5 % |mu| books
over 1 bar and over 5 bars (``path_close``, when the artifact has it), absolute and market-relative, net of the round
trip 0.0016. A diagnostic: the selection, the outputs and the identity of a run are not changed.

PURPOSE:  one fold's VAL / TEST reading after every epoch (rank IC, lean, books), to see when a recipe loses its signal.
TAGS:     tools, epoch probe, diagnostic, rank ic, early stopping, overfitting, books, rolling fold 0
PITFALLS: Configs live in docs/jobs/probes/ (they are not Colab job files: tests/jobs check docs/jobs/*.json as jobs).
  The books use the taker round trip 0.0016, not the maker 0.0004 of round 5 on. Early stop is off, so it trains every
  epoch it is given; the EMA copy is read when train.ema_decay is set.
"""
import argparse
import json

import numpy as np
import pandas as pd

from nig_timenet_torch.core.config import from_dict, updated
from nig_timenet_torch.jobs.rolling import RollingConfig, rolling_settings, run_settings
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow import flat_run, run_common
from nig_timenet_torch.workflow import rolling_run as rr
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.rolling import rolling_folds

RT = 0.0016
ap = argparse.ArgumentParser(prog="python -m tools.epoch_probe")
ap.add_argument("config")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--artifact")
args = ap.parse_args()
raw = json.load(open(args.config))
raw = raw["config"] if "config" in raw else raw
if args.artifact:
    raw = {**raw, "artifact": args.artifact}
seed, out = args.seed, args.out
cfg = from_dict(RollingConfig, raw)
s = updated(run_settings(cfg), {"train.epochs": args.epochs, "train.early_stop.patience": 999})
ro = rolling_settings(cfg)
art = run_common.load_data(s)
fold = rolling_folds(art.dataset, ro)[0]
run = rr._fold_run(s, ro, art, fold, seed, out, out + "/ckpt")
steps.build(run)
X = {st: flat_run.flat_inputs(run.dataset, run.idx[st], s.split.cross_section, s.split.coin_channel,
                              s.data.input_timeframes) for st in ("val", "test")}
rows = []


def book(score, ret, ts, q, relative=False):
    sc = score - pd.Series(score).groupby(ts).transform("mean").to_numpy() if relative else score
    r = ret - pd.Series(ret).groupby(ts).transform("mean").to_numpy() if relative else ret
    ok = np.isfinite(r)
    th = np.quantile(np.abs(sc[ok]), 1 - q)
    sel = ok & (np.abs(sc) >= th)
    pnl = np.sign(sc[sel]) * r[sel] - RT
    return {"net": float(pnl.mean()), "hit": float(np.mean(pnl > 0)), "long": float(np.mean(sc[sel] > 0)),
            "n": int(sel.sum())}


def probe(row):
    model = run.trainer.model
    was = model.training
    ema = run.trainer.ema
    if ema is not None:                       # read the EMA copy (what selection and the final model use)
        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow)
    res = {"epoch": row["epoch"], "val_sel": row.get("val_selection_metric")}
    for st in ("val", "test"):
        x, y = X[st]
        t = flat_run.predict_stage(run.trainer, run.dataset, run.idx[st], x, run.ident, run.device, stage=st,
                                   train_end=run.bounds[0], chunk=s.evaluation.chunk, fold=0)
        mu = t["y_close"].to_numpy(np.float64) / 100.0
        r1 = y["y_close_reg"].numpy().reshape(-1).astype(np.float64) / 100.0
        r5 = y["path_close"].numpy()[:, 4].astype(np.float64) if "path_close" in y else np.full(len(mu), np.nan)
        ts = pd.to_datetime(t["timestamp"]).dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype(np.int64)
        g = pd.DataFrame({"t": ts, "mu": mu, "r": r1}).groupby("t").mean()
        d = {"ic": metrics.rank_ic(r1, mu, ts), "long_share": float(np.mean(mu > 0)),
             "mean_mu_bp": float(mu.mean() * 1e4), "sd_mu_bp": float(mu.std() * 1e4),
             "lean_corr": float(g["mu"].corr(g["r"])),
             "top1_r1": book(mu, r1, ts, 0.01), "top5_r1": book(mu, r1, ts, 0.05),
             "top1_r5": book(mu, r5, ts, 0.01), "top5_r5": book(mu, r5, ts, 0.05),
             "rel_top5_r5": book(mu, r5, ts, 0.05, relative=True), "rel_top1_r5": book(mu, r5, ts, 0.01, True)}
        res[st] = d
    if ema is not None:
        model.load_state_dict(live)
    model.train(was)
    rows.append(res)
    json.dump(rows, open(f"{out}/epoch_probe_seed{seed}.json", "w"), indent=1)
    te = res["test"]
    v = res["val"]
    print(f"ep {res['epoch']:2d} | TEST ic {te['ic']:+.4f} long {te['long_share']:.2f} "
          f"mean_mu {te['mean_mu_bp']:+.1f}bp sd {te['sd_mu_bp']:.1f}bp lean {te['lean_corr']:+.2f} | "
          f"top1 r1 {te['top1_r1']['net'] * 100:+.3f}% (L {te['top1_r1']['long']:.2f}) "
          f"top1 r5 {te['top1_r5']['net'] * 100:+.3f}% top5 r5 {te['top5_r5']['net'] * 100:+.3f}% | "
          f"rel top1 r5 {te['rel_top1_r5']['net'] * 100:+.3f}% | VAL ic {v['ic']:+.4f} "
          f"long {v['long_share']:.2f} top1 r5 {v['top1_r5']['net'] * 100:+.3f}%", flush=True)


steps.fit(run, on_epoch=probe)
print("done")
