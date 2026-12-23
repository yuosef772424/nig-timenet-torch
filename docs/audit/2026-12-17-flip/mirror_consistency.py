"""How consistent is a model with its own mirror, and are the consistent rows more accurate? (no training, no battery)
Usage (Colab; PYTHONPATH must reach docs/audit/2026-12-17-flip and docs/audit/2026-12-17-battery):
  python mirror_consistency.py single ARTIFACT OUT FOLDER [FOLDER ...] [--timeframes 4h]
      FOLDER = a flip-real-* folder holding <ARM>-s<SEED>/ (reloaded as battery_flip_real.py does).
  python mirror_consistency.py wf ARTIFACT OUT RUN_DIR JOB_JSON NAME --arm P|D|T [--folds 0,1,2] [--seeds 0,1,2]
      RUN_DIR = a flip_decomp.py OUT (fold_<fff>_seed_<s>/best.pt); only folds with fold_row.json are read. Each fold is
      rebuilt like flip_decomp.py (rolling_run._fold_run + steps.build), arm D / T wrapped with Decomp / Twin, the
      fold best weights loaded; mu / mu_m are the INNER model close mean on x / mirror(x) (arm P: the model), and the
      official output (the wrapper's) is read as well.
Per model and per stage (val, test): mu on the windows and mu_m on their mirror (mirror_fn, centres = TRAIN medians).
consistent = sign(mu) != sign(mu_m) (a perfectly mirror-consistent model has sign(mu_m) = -sign(mu)). Reported: the
consistent share, corr(mu, -mu_m), the direction accuracy of sign(mu) against the label sign (label up = label > 0)
overall / on consistent / on inconsistent rows with counts and the label's base rate (share up) in each subset, the same
for sign((mu - mu_m) / 2), the within-timestamp rank IC of mu (against the raw return, the same ranks as the label's) on
all / consistent / inconsistent rows, and the consistent rows' accuracy by quintile of |mu - mu_m| / 2.
Label: the coin's return future_close / last_close - 1 (arm A), the return minus its timestamp's median (relative arms).
With ``--rows DIR`` (wf) also DIR/<ARM>_fold<f>_seed<s>.parquet: stage, timestamp, asset, mu, mu_m, sigma (hypot of
epistemic and aleatoric of the close), y (relative label), ret per VAL and TEST row.
Writes OUT/<model>.json (single: <folder>_<ARM>-s<SEED>; wf: <NAME>_fold<f>_seed<s>) and OUT/SUMMARY.md (rebuilt from
every json in OUT: one row per model x stage)."""

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "2026-12-17-battery"))
import flip_decomp  # noqa: E402
import flip_real  # noqa: E402

from nig_timenet_torch.core.config import from_dict  # noqa: E402
from nig_timenet_torch.core.schema import LAST_COLUMNS  # noqa: E402
from nig_timenet_torch.jobs import rolling as rolling_job  # noqa: E402
from nig_timenet_torch.stats import metrics  # noqa: E402
from nig_timenet_torch.trainer.channel_batches import fit_inputs  # noqa: E402
from nig_timenet_torch.workflow import flat_run, rolling_run, run_common  # noqa: E402
from nig_timenet_torch.workflow import run as steps  # noqa: E402
from nig_timenet_torch.workflow.rolling import rolling_folds  # noqa: E402

MU = flip_real.MU
STAGES = ("val", "test")


def _acc(pred_up: np.ndarray, up: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    return {"n": n, "acc": float((pred_up[mask] == up[mask]).mean()) if n else float("nan"),
            "base_up": float(up[mask].mean()) if n else float("nan")}


def _ic(ret, mu, ts, mask) -> float:
    return float(metrics.rank_ic(ret[mask], mu[mask], ts[mask])) if mask.sum() > 1 else float("nan")


def analyse(mu, mu_m, ret, ts, relative: bool) -> dict:
    """The consistency reading of one stage (all arrays aligned to the rows)."""
    mu, mu_m, ret, ts = (np.asarray(a) for a in (mu, mu_m, ret, ts))
    label = ret - pd.Series(ret).groupby(ts).transform("median").to_numpy() if relative else ret
    up = label > 0
    cons = np.sign(mu) != np.sign(mu_m)
    allr, inc = np.ones(len(mu), bool), ~cons
    sym = (mu - mu_m) / 2
    out = {"n": int(len(mu)), "label": "relative" if relative else "absolute", "consistent_share": float(cons.mean()),
           "corr_mu_negmirror": float(np.corrcoef(mu, -mu_m)[0, 1]), "mu_up_share": float((mu > 0).mean()),
           "label_up_share": float(up.mean())}
    for tag, sig in (("mu", mu), ("sym", sym)):
        out[f"acc_{tag}"] = {name: _acc(sig > 0, up, m) for name, m in (("all", allr), ("consistent", cons),
                                                                         ("inconsistent", inc))}
    out["ic_mu"] = {name: _ic(ret, mu, ts, m) for name, m in (("all", allr), ("consistent", cons),
                                                              ("inconsistent", inc))}
    strength = np.abs(sym)
    ci = np.flatnonzero(cons)
    quint = []
    if len(ci) >= 5:
        edges = np.quantile(strength[ci], np.linspace(0, 1, 6))
        which = np.clip(np.searchsorted(edges, strength[ci], side="right") - 1, 0, 4)
        for q in range(5):
            m = np.zeros(len(mu), bool)
            m[ci[which == q]] = True
            quint.append({"quintile": q + 1, "strength_lo": float(edges[q]), "strength_hi": float(edges[q + 1]),
                          **_acc(sym > 0, up, m)})
    out["consistent_by_strength_quintile"] = quint
    return out


def read_stage(run, stage: str, mirror, model=None, official=None, rows: list | None = None):
    """(mu, mu_m, ret, ts, official mu) of ``run``'s stage; mu / mu_m from ``model`` (default the run's model). With
    ``rows`` (a list) the row-level frame of the stage (stage, timestamp, asset, mu, mu_m, sigma, y, ret) is
    appended."""
    x, _ = run.inputs_of(stage)
    keep = run.trainer.model

    def pred(m, xx):
        run.trainer.model = m
        try:
            tab = flat_run.predict_stage(run.trainer, run.dataset, run.idx[stage], xx, run.ident, run.device,
                                         stage=stage, train_end=run.bounds[0], chunk=run.settings.evaluation.chunk,
                                         fold=run.fold)
        finally:
            run.trainer.model = keep
        pred.tab = tab
        return tab[MU].to_numpy(np.float64), pd.DatetimeIndex(tab["timestamp"]).asi8

    m = model if model is not None else keep
    mu, ts = pred(m, x)
    tab = pred.tab
    mu_m, _ = pred(m, mirror(x))
    off = pred(official, x)[0] if official is not None else None
    lc = np.asarray(run.dataset["last_candles"])[np.asarray(run.idx[stage])]
    ret = lc[:, LAST_COLUMNS.index("future_close")] / lc[:, LAST_COLUMNS.index("last_close")] - 1.0
    if rows is not None:
        keys = flip_real.head_spec("nig_regression", "close").extra_output_keys
        sigma = np.hypot(tab[keys["epistemic"]].to_numpy(np.float64), tab[keys["aleatoric"]].to_numpy(np.float64))
        y = ret - pd.Series(ret).groupby(ts).transform("median").to_numpy()
        rows.append(pd.DataFrame({"stage": stage, "timestamp": tab["timestamp"].to_numpy(),
                                  "asset": tab["asset"].to_numpy(), "mu": mu, "mu_m": mu_m, "sigma": sigma, "y": y,
                                  "ret": ret}))
    return mu, mu_m, ret, ts, off


def _official(rec: dict, off, ret, ts, relative: bool) -> None:
    label = ret - pd.Series(ret).groupby(ts).transform("median").to_numpy() if relative else ret
    rec["official"] = {"up_share": float((off > 0).mean()), "acc": float(((off > 0) == (label > 0)).mean()),
                       "ic": float(metrics.rank_ic(ret, off, ts))}


def write(out: Path, name: str, rec: dict) -> None:
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")


def do_single(a) -> None:
    import battery_flip_real as bfr

    from nig_timenet_torch.data_io.loading import LoaderSettings  # noqa: F401
    out = Path(a.out)
    timeframes = [t for t in a.timeframes.split(",") if t]
    for f in map(Path, a.folders):
        for d in sorted(f.glob("*-s[0-9]*")):
            arm, _, seed = d.name.partition("-s")
            if d.name.endswith("-out") or not seed.isdigit() or not (d / d.name / "best.pt").is_file():
                continue
            name = f"{f.name}_{d.name}"
            if (out / f"{name}.json").is_file():
                print(f"{name}: done before", flush=True)
                continue
            try:
                run, how = bfr.rebuild(a.artifact, d, arm, int(seed), a.epochs, timeframes)
                mirror, _ = flip_real.mirror_fn(list(run.dataset["feature_order"]), run.x["train"])
                rec = {"model": name, "arm": arm, "seed": int(seed), "weights": how}
                for st in STAGES:
                    mu, mu_m, ret, ts, _ = read_stage(run, st, mirror)
                    rec[st] = analyse(mu, mu_m, ret, ts, relative=arm != "A")
                write(out, name, rec)
                print(f"{name}: ok", flush=True)
            except Exception as e:
                traceback.print_exc()
                (out / "ERRORS.txt").open("a").write(f"{name}: {type(e).__name__}: {e}\n")


def do_wf(a) -> None:
    from nig_timenet_torch.trainer import checkpoint  # noqa: F401
    out, run_dir = Path(a.out), Path(a.run_dir)
    job = json.loads(Path(a.job).read_text())
    folds_req = [int(v) for v in a.folds.split(",")]
    seeds = [int(v) for v in a.seeds.split(",")]
    cfg_dict = dict(job["config"])
    cfg_dict["rolling"] = {**cfg_dict["rolling"], "seeds": seeds, "stack_seeds": False, "fold_ids": folds_req}
    scratch = Path(tempfile.mkdtemp(prefix="mc_"))
    cfg_dict.update({"workers": 1, "run_dir": str(scratch / "ckpt")})
    cfg = from_dict(rolling_job.RollingConfig, cfg_dict)
    settings, rolling = rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)
    art = run_common.load_data(settings)
    for fold in rolling_folds(art.dataset, rolling):
        for seed in seeds:
            src = rolling_run.fold_dir(run_dir, fold.index, seed)
            name = f"{a.name}_fold{fold.index}_seed{seed}"
            if not (src / "fold_row.json").is_file() or not (src / "best.pt").is_file():
                print(f"{name}: no finished fold, skipped", flush=True)
                continue
            rows_file = Path(a.rows) / f"{a.arm}_fold{fold.index}_seed{seed}.parquet" if a.rows else None
            if (out / f"{name}.json").is_file() and (rows_file is None or rows_file.is_file()):
                print(f"{name}: done before", flush=True)
                continue
            try:
                run = rolling_run._fold_run(settings, rolling, art, fold, seed, scratch, scratch / "ckpt")
                steps.build(run)
                mirror, _ = flip_real.mirror_fn(list(run.dataset["feature_order"]), fit_inputs(run.x["train"]))
                inner = run.trainer.model
                model = inner
                if a.arm == "D":
                    model = flip_decomp.Decomp(inner, mirror)
                elif a.arm == "T":
                    import copy
                    model = flip_decomp.Twin(inner, copy.deepcopy(inner), mirror)
                model.load_state_dict(checkpoint.load_best(src))
                model.eval()
                rec = {"model": name, "arm": a.arm, "fold": fold.index, "seed": seed, "weights": str(src / "best.pt")}
                rows = [] if a.rows else None
                for st in STAGES:
                    mu, mu_m, ret, ts, off = read_stage(run, st, mirror, model=inner,
                                                        official=model if model is not inner else None, rows=rows)
                    rec[st] = analyse(mu, mu_m, ret, ts, relative=True)
                    if off is not None:
                        _official(rec[st], off, ret, ts, True)
                write(out, name, rec)
                if rows is not None:
                    Path(a.rows).mkdir(parents=True, exist_ok=True)
                    frame = pd.concat(rows, ignore_index=True)
                    frame.to_parquet(Path(a.rows) / f"{a.arm}_fold{fold.index}_seed{seed}.parquet",
                                     index=False)
                    rec["rows_written"] = {st: int((frame["stage"] == st).sum()) for st in STAGES}
                    write(out, name, rec)
                print(f"{name}: ok", flush=True)
            except Exception as e:
                traceback.print_exc()
                (out / "ERRORS.txt").open("a").write(f"{name}: {type(e).__name__}: {e}\n")


def summary(out: Path) -> None:
    rows = []
    for p in sorted(out.glob("*.json")):
        rec = json.loads(p.read_text())
        for st in STAGES:
            r = rec.get(st)
            if not r:
                continue
            row = {"model": rec["model"], "stage": st, "n": r["n"], "cons_share": r["consistent_share"],
                   "corr": r["corr_mu_negmirror"]}
            for sig in ("mu", "sym"):
                for sub in ("all", "consistent", "inconsistent"):
                    d = r[f"acc_{sig}"][sub]
                    row[f"{sig}_acc_{sub}"] = d["acc"]
                    if sig == "mu":
                        row[f"{sig}_n_{sub}"], row[f"{sig}_base_{sub}"] = d["n"], d["base_up"]
            for sub in ("all", "consistent", "inconsistent"):
                row[f"ic_{sub}"] = r["ic_mu"][sub]
            row["q_acc"] = " / ".join(f"{q['acc']:.3f}" for q in r["consistent_by_strength_quintile"])
            if "official" in r:
                row.update({"off_acc": r["official"]["acc"], "off_ic": r["official"]["ic"]})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)

    def cell(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (out / "SUMMARY.md").write_text("# mirror consistency (acc = share of sign(mu) equal to the label's sign; base = "
                                    "share of label up; q_acc = consistent rows by quintile of |mu - mu_m| / 2, "
                                    "weakest first)\n\n" + "\n".join([head, *body]) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("single")
    s.add_argument("artifact"), s.add_argument("out"), s.add_argument("folders", nargs="+")
    s.add_argument("--timeframes", default="4h"), s.add_argument("--epochs", type=int, default=8)
    w = sub.add_parser("wf")
    for k in ("artifact", "out", "run_dir", "job", "name"):
        w.add_argument(k)
    w.add_argument("--arm", required=True, choices=("P", "D", "T"))
    w.add_argument("--rows", default="", help="OUT_DIR for the row-level parquet of every fold-seed (VAL and TEST)")
    w.add_argument("--folds", default="0,1,2"), w.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (do_single if a.cmd == "single" else do_wf)(a)
    summary(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
