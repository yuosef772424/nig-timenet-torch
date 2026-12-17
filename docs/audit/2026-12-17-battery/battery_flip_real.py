"""Battery on the single-split mirror runs of docs/audit/2026-12-17-flip/flip_real.py (model reload, no training).
Usage: python battery_flip_real.py ARTIFACT DRIVE_OUT FOLDER [FOLDER ...] [--timeframes 4h] [--variants ...]

FOLDER holds <ARM>-s<SEED>/ (flip_real.py's OUT_DIR of one arm and seed: results.jsonl, <ARM>-s<SEED>/ = run_dir with
best.pt, <ARM>-s<SEED>-out/). For each, the run
is rebuilt exactly as flip_real.main does (same overrides, ARM_SETTINGS[arm], epochs 8, the seed; no fit), the best
weights are restored (run_restore.restore, else load_best into the model) and the close mean is predicted on the VAL and
the TEST stage, on x and on mirror(x) (mirror_fn with the TRAIN medians). Variants of the close mean:
  plain = mu;  sym = (mu - mu_mirror) / 2;  odd_xs = sym + [(mu + mu_mirror) / 2 minus its timestamp mean].
VAL is the run's own VAL stage, so the standard battery applies (battery_rerun.run_tables). Arm A (absolute label) uses
the normal decode; arms R / RB / RC (relative label) decode with centre 0, exactly as battery_rerun.py; p_dir is the
Gaussian P(mu > 0) (class column dropped). High / low heads keep their plain values in every variant.
Output: DRIVE_OUT/<folder>_<ARM>-s<SEED>/<variant>/{battery_report.txt,battery_profit.json}, SUMMARY.md, summary.csv."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "2026-12-17-flip"))
import battery_rerun as br  # noqa: E402
import flip_real  # noqa: E402

from nig_timenet_torch.core.config import updated  # noqa: E402
from nig_timenet_torch.data_io.loading import LoaderSettings  # noqa: E402
from nig_timenet_torch.eval.battery_lib import DEFAULT_COST_PER_SIDE  # noqa: E402
from nig_timenet_torch.model.architectures import ModelSettings  # noqa: E402
from nig_timenet_torch.trainer import checkpoint  # noqa: E402
from nig_timenet_torch.workflow import flat_run  # noqa: E402
from nig_timenet_torch.workflow import run as steps  # noqa: E402
from nig_timenet_torch.workflow.battery_run import PROFIT_JSON, profit_json, run_tables  # noqa: E402
from nig_timenet_torch.workflow.run_restore import restore  # noqa: E402
from nig_timenet_torch.workflow.settings import RunSettings  # noqa: E402

MU = flip_real.MU
FLIP_VARIANTS = ("plain", "sym", "odd_xs")


def rebuild(art: str, folder: Path, arm: str, seed: int, epochs: int, timeframes):
    """The run of flip_real.main for (arm, seed) with the best weights restored; nothing is trained."""
    s = RunSettings(run_dir=str(folder / f"{arm}-s{seed}"), data=LoaderSettings(name=art, local_dir=""))
    s = updated(s, {"train.epochs": epochs, "train.device": "cuda" if torch.cuda.is_available() else "cpu",
                    "split.cross_section": True, "train.seed": seed, "train.cross_section_loss": "rank_ic",
                    "train.selection_metric": "val_rank_ic_reg", "train.early_stop.patience": 3,
                    "evaluation.battery.enabled": False, "split.max_rows": 100000, "split.top_coins": 100,
                    "data.input_timeframes": tuple(timeframes), "train.batch_size": 512, "train.lr": 3e-4,
                    **flip_real.ARM_SETTINGS[arm], "model": ModelSettings("modular", {"preset": ["relative"]})})
    run = steps.build(steps.prepare(s, None))
    try:
        restore(run)
        how = "restore"
    except ValueError as e:      # a changed identity (device / commit): load the saved best weights by hand
        run.trainer.model.load_state_dict(checkpoint.load_best(Path(s.run_dir)))
        how = f"load_best (restore refused: {str(e)[:120]})"
    run.trainer.model.eval()
    return run, how


def predict_stage(run, stage: str, x) -> pd.DataFrame:
    return flat_run.predict_stage(run.trainer, run.dataset, run.idx[stage], x, run.ident, run.device, stage=stage,
                                  train_end=run.bounds[0], chunk=run.settings.evaluation.chunk, fold=run.fold)


def variant_tables(run, mirror, stage: str) -> dict:
    x, _ = run.inputs_of(stage)
    tab, tab_m = predict_stage(run, stage, x), predict_stage(run, stage, mirror(x))
    mu, mu_m = tab[MU].to_numpy(np.float64), tab_m[MU].to_numpy(np.float64)
    ts = pd.DatetimeIndex(tab["timestamp"]).asi8
    odd = (mu - mu_m) / 2
    out = {"plain": mu, "sym": odd, "odd_xs": odd + flip_real._xs_demean((mu + mu_m) / 2, ts)}
    return {v: tab.assign(**{MU: m}) for v, m in out.items()}


def run_one(real, art, parent: Path, base: Path, arm: str, seed: int, variants, drive: Path, epochs,
            timeframes) -> list[dict]:
    name = f"{parent.name}_{arm}-s{seed}"
    run, how = rebuild(art, base, arm, seed, epochs, timeframes)
    mirror, _ = flip_real.mirror_fn(list(run.dataset["feature_order"]), run.x["train"])
    stages = {st: variant_tables(run, mirror, st) for st in ("val", "test")}
    rows = []
    for v in variants:
        t0 = time.time()
        val = br.battery_table(stages["val"][v], real, "raw", "mu")
        test = br.battery_table(stages["test"][v], real, "raw", "mu")
        out = drive / name / v
        sections = run_tables(val, test, cost=DEFAULT_COST_PER_SIDE, n_variants=1, out_dir=out)
        meta = {"n_val": len(val), "n_test": len(test), "battery_s": round(time.time() - t0, 1)}
        profit = {"cost_per_side": DEFAULT_COST_PER_SIDE, "n_variants": 1, "variant": v, "p_dir": "mu",
                  "weights": how, "_meta": meta, **profit_json(sections)}
        (out / PROFIT_JSON).write_text(json.dumps(profit, indent=1, default=float), encoding="utf-8")
        rows.append({"run": name, "arm": arm, "seed": seed, "variant": v, **meta, **br.summary_row(profit)})
        print(f"{name} {v}: ok {meta} weights={how[:20]}", flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artifact")
    ap.add_argument("drive_out")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--variants", default=",".join(FLIP_VARIANTS))
    ap.add_argument("--timeframes", default="4h")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args(argv)
    variants = [v for v in a.variants.split(",") if v]
    timeframes = [t for t in a.timeframes.split(",") if t]
    drive = Path(a.drive_out)
    drive.mkdir(parents=True, exist_ok=True)
    real = br.Realised(a.artifact, timeframes)
    rows, errors = [], []
    for f in map(Path, a.folders):
        for d in sorted(f.glob("*-s[0-9]*")):
            arm, _, seed = d.name.partition("-s")
            if d.name.endswith("-out") or not seed.isdigit() or not (d / d.name / "best.pt").is_file():
                continue
            if all((drive / f"{f.name}_{d.name}" / v / PROFIT_JSON).is_file() for v in variants):
                print(f"{f.name}_{d.name}: done before, read back", flush=True)
                for v in variants:
                    pj = json.loads((drive / f"{f.name}_{d.name}" / v / PROFIT_JSON).read_text(encoding="utf-8"))
                    rows.append({"run": f"{f.name}_{d.name}", "arm": arm, "seed": int(seed), "variant": v,
                                 **pj.get("_meta", {}), **br.summary_row(pj)})
                continue
            try:
                rows += run_one(real, a.artifact, f, d, arm, int(seed), variants, drive, a.epochs, timeframes)
            except Exception as e:
                errors.append(f"{f.name}_{d.name}: {type(e).__name__}: {e}")
                traceback.print_exc()
            if rows:
                pd.DataFrame(rows).to_csv(drive / "summary.csv", index=False)
                write_md(rows, drive)
    if errors:
        (drive / "ERRORS.txt").write_text("\n".join(errors) + "\n")
    print(f"done: {len(rows)} rows, {len(errors)} errors", flush=True)
    return 0


def write_md(rows: list[dict], drive: Path) -> None:
    df = pd.DataFrame(rows)
    lead = ["run", "variant", "n_val", "n_test"]
    cols = lead + [c for c in br.MAIN if c in df.columns]
    text = "# battery_flip_real (summary.csv holds every column)\n\n" + br._md(df[cols]) + "\n"
    (drive / "SUMMARY.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
