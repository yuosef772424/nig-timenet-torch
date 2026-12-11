"""Round C2 (PREREGISTERED.md "Round C2"): a gradient-boosted-tree baseline, no network. Per fold of the Y365
rolling split (docs/jobs/modular-rolling-y365-001.json, the same TRAIN / VAL / TEST rows the network sees: the
workflow's own fold code, no training), a GBM on the window's last bar (18 channels) plus the same 18 centred on the
timestamp's mean, target = the close label of the network (`y_close_reg`, centred on the timestamp's mean = the
network's "relative"; the network's risk scaling needs its own difficulty head, which a tree does not have, so it is
not applied). One model per fold, seed 0, early stopping on VAL. Hyper-parameters are FIXED here, written before the
first run (no search on TEST).
Books: E5's split book (top / bottom 2.5 % per timestamp, 5-bar hold on the centred move, maker 0.0004 a trade) on the
C2 score and on the e8 seed-ensemble margin, both EQUALLY sized (w = 1), per capital (day P&L / the day's trade count).
Rule: "C2 reaches the network" if pooled C2 day mean >= 0.70 x e8's AND C2's block CI90 low > 0.
Usage: c2_gbm.py ART_DIR OUT_DIR RUN_OUT [RUN_OUT ...]
  ART_DIR  a copy of the y365_23_path5 artifact;  OUT_DIR  where c2.txt and the per-fold scores go;
  RUN_OUT  the e8 out folders (modular-rolling-y365{,b,c,d}-001/out)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from account import block_ci
from books_r11 import RT, margin
from books_side import sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

from nig_timenet_torch.core.config import from_dict, updated
from nig_timenet_torch.core.schema import reg_label_key
from nig_timenet_torch.jobs.rolling import RollingConfig, rolling_settings, run_settings
from nig_timenet_torch.workflow import flat_run, rolling_run, run_common
from nig_timenet_torch.workflow.prediction_table import table_meta
from nig_timenet_torch.workflow.rolling import fold_with_val, rolling_folds

JOB = Path(__file__).resolve().parents[3] / "jobs" / "modular-rolling-y365-001.json"
# fixed before the first run (PREREGISTERED.md Round C2): no search, no look at TEST
PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.8,
              subsample_freq=1, random_state=0, n_jobs=8, verbose=-1)
EARLY = 50
KEY = ["time", "coin"]
CHANNELS = 18


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def features(x):
    """(n, 36): the last bar's 18 channels and the same minus the timestamp's mean; and the timestamp ids (n,)."""
    last = x[:, -1, :].numpy()
    ids = np.rint(last[:, -1]).astype(np.int64)
    a = last[:, :-1]
    assert a.shape[1] == CHANNELS, a.shape
    c = a - pd.DataFrame(a).groupby(ids).transform("mean").to_numpy()
    return np.concatenate([a, c], axis=1), ids


def rank_ic(score, label, ids):
    d = pd.DataFrame({"s": score, "y": label, "g": ids})
    v = d.groupby("g").apply(lambda g: g["s"].rank().corr(g["y"].rank()) if len(g) > 2 else np.nan,
                             include_groups=False)
    return float(v.mean())


def day_eq(j, side, ret, cost):
    """Per-capital day P&L of an equally sized book: the day's mean over its trades of side x move - cost."""
    sel = (side != 0) & np.isfinite(ret)
    pnl = pd.Series(side[sel] * ret[sel] - cost)
    return pnl.groupby(j["time"].dt.floor("D").to_numpy()[sel]).mean()


def line(name, per_fold):
    pooled = pd.concat(per_fold)
    lo, hi = block_ci(per_fold)
    sr = pooled.mean() / pooled.std()
    return (f"  {name:4s} day {pooled.mean() * 100:+.3f}% [block90 {lo * 100:+.3f}, {hi * 100:+.3f}] SR/day {sr:.4f} "
            f"folds>0 {sum(f.mean() > 0 for f in per_fold)}/{len(per_fold)} | per fold "
            + " ".join(f"{f.mean() * 100:+.2f}" for f in per_fold)), float(pooled.mean()), float(lo)


def fit_fold(Xtr, ytr, Xva, yva):
    try:
        import lightgbm as lgb
    except ImportError as e:     # the reader fixes LightGBM; the fallback is the pre-registered scikit-learn model
        raise SystemExit("lightgbm is not importable: pip install lightgbm (pre-registered fallback: sklearn "
                         "HistGradientBoostingRegressor, not wired here)") from e
    m = lgb.LGBMRegressor(**PARAMS)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(EARLY, verbose=False)])
    return m


def main(art_dir, out_dir, *run_outs):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = Tee(out / "c2.txt")
    job = json.load(open(JOB))["config"]
    job.update({"artifact": art_dir, "device": "cpu", "run_dir": str(out / "scratch")})
    cfg = from_dict(RollingConfig, job)
    settings, rolling = run_settings(cfg), rolling_settings(cfg)
    settings = updated(settings, {"train.seed": 0})
    art = run_common.load_data(settings)
    ds = art.dataset
    key = reg_label_key("close")
    runs, e8_folds = runs_and_folds(*run_outs)
    log(f"== C2 GBM {PARAMS} early stopping {EARLY} on VAL; label {key} centred on the timestamp; e8 runs {len(runs)}, "
        f"e8 folds {len(e8_folds)}")
    c2_days, e5_days, cov, ics = [], [], [], []
    for fold in rolling_folds(ds, rolling):
        name = f"fold_{fold.index:03d}"
        if name not in e8_folds:
            log(f"== {name}: no e8 table, skipped")
            continue
        run = rolling_run._fold_run(settings, rolling, art, fold, 0, out / "scratch", None)
        _, cut_v = fold_with_val(fold, rolling.embargo, rolling.val_share)
        xs, ys, ids = {}, {}, {}
        for stage in ("train", "val", "test"):
            if stage == "test":
                x, y = flat_run.flat_inputs(ds, run.idx["test"], settings.split.cross_section,
                                            settings.split.coin_channel, settings.data.input_timeframes)
            else:
                x, y = run.x[stage], run.y[stage]
            xs[stage], ids[stage] = features(x)
            lab = y[key].numpy().astype(np.float64)
            ys[stage] = lab - pd.Series(lab).groupby(ids[stage]).transform("mean").to_numpy()
        model = fit_fold(xs["train"], ys["train"], xs["val"], ys["val"])
        score_val = model.predict(xs["val"])
        ic = rank_ic(score_val, ys["val"], ids["val"])
        ics.append(ic)
        score = model.predict(xs["test"])
        meta = table_meta(ds, run.idx["test"], stage="test", fold=fold.index, train_end=fold.train_end)
        t = pd.to_datetime(pd.Series(np.asarray(meta["prediction_made_at"]))).dt.tz_localize(None)
        sc = pd.DataFrame({"time": t.to_numpy(), "coin": np.asarray(meta["asset"]), "c2": score})
        sc.to_parquet(out / f"c2_scores_{name}.parquet")
        # the network's TEST frame of the same fold (seed 0 of the first run) and the e8 ensemble margin
        tabs = [load(f"{o}/{name}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t_[KEY].assign(m=margin(t_)).set_index(KEY)["m"].reindex(idx).to_numpy() for t_ in tabs], axis=0)
        c2 = sc.set_index(KEY)["c2"].reindex(idx).to_numpy()
        cov.append(float(np.isfinite(c2).mean()))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        e5 = day_eq(j, sides(m, ts, "split"), rk, RT)
        c2d = day_eq(j, sides(c2, ts, "split"), rk, RT)
        e5_days.append(e5.sort_index())
        c2_days.append(c2d.sort_index())
        log(f"== {name}: VAL rank IC {ic:+.4f}, best iteration {model.best_iteration_}, rows train {len(ys['train'])} "
            f"val {len(ys['val'])} test {len(ys['test'])}, join coverage {cov[-1]:.4f}")
    la, c2m, c2lo = line("C2", c2_days)
    lb, e5m, _ = line("e8 E5", e5_days)
    log("== equal sizing (w = 1), per capital, cost 0.0004 a trade, centred 5-bar move")
    log(la)
    log(lb)
    both = pd.concat([pd.concat(c2_days).rename("c2"), pd.concat(e5_days).rename("e5")], axis=1).dropna()
    log(f"== day correlation of C2 and E5: {both['c2'].corr(both['e5']):+.3f} on {len(both)} common days")
    log(f"== join coverage per fold: {' '.join(f'{c:.4f}' for c in cov)}; VAL rank IC per fold: "
        + " ".join(f"{i:+.4f}" for i in ics))
    log(f"C2 reaches the network: {bool(c2m >= 0.70 * e5m and c2lo > 0)}   (C2 {c2m * 100:+.3f}% vs 0.70 x e8 "
        f"{0.7 * e5m * 100:+.3f}%, C2 CI90 low {c2lo * 100:+.3f}%)")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    main(*sys.argv[1:])
