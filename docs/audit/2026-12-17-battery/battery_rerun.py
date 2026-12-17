"""Battery on the SAVED outputs of earlier walk-forward runs (no model is reloaded).
Usage: python battery_rerun.py ARTIFACT RUN_OUT_DIR DRIVE_OUT [--variants raw,xs] [--timeframes 4h]

RUN_OUT_DIR holds fold_<fff>_seed_<s>/test_table.parquet (a rolling run trained with the battery off: a RELATIVE target
run is skipped by battery_step, and only TEST tables were saved). Method (decided, not changed here):
1. VAL of fold k, seed s = the TEST table of fold k-1 of the same seed (an earlier, out-of-sample period); fold 0 is
   skipped, so the battery's VAL-fitted thresholds come from data before fold k's test window.
2. The signal is the close mean of the table (``head_spec("nig_regression", "close").output_keys["mu"]``) in the label's
   units (return x ``reg_target_scale``). The relative label (the coin's return minus its timestamp's median) is read as
   the coin's own expected return with centre 0 (no market level): the artifact's own price codec ("return", own anchor)
   decodes mu as price = last * (1 + mu / scale). Variant "raw" = mu as is; "xs" = mu minus its timestamp's median.
   The same variant is applied to the high and low means (each relative to its own head's median). The realised
   outcome is the coin's real price path from the artifact's last_candles (future_close / future_high_max /
   future_low_min over last_*), matched by (timestamp, asset). For an ABSOLUTE-label run (sa0) the same code is the
   normal battery decode (nothing to centre: mu already is the coin's own return).
3. run_tables(val, test) with DEFAULT_COST_PER_SIDE and n_variants 1; per fold-seed-variant a battery_report.txt and a
   battery_profit.json; per run a SUMMARY.md and summary.csv (the stats and verdict fields of profit_json).
p_dir (the probability the trading rules read) is the Gaussian P(mu > 0) from the close mean and its NIG std (the
class-head column is dropped), so that the signal IS mu and the two variants differ; ``--p-dir class`` keeps the table's
class head instead."""

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import LAST_COLUMN_INDEX, TARGET_COLUMNS, TS_COL
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.data_io.loading import LoaderSettings, load_dataset
from nig_timenet_torch.data_io.target_codec import TARGET_CODECS, anchor_and_future
from nig_timenet_torch.eval.battery_adapter import to_battery_table
from nig_timenet_torch.eval.battery_lib import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.workflow import flat_run, run_common
from nig_timenet_torch.workflow.battery_run import PROFIT_JSON, profit_json, run_tables, stage_atr

FOLD = re.compile(r"fold_(\d+)_seed_(\d+)")
VARIANTS = ("raw", "xs")


class Realised:
    """The artifact's real prices of every row, looked up by (timestamp ns, asset)."""

    def __init__(self, artifact: str, timeframes=()):
        self.ds = load_dataset(LoaderSettings(name=artifact, local_dir="")).dataset
        self.lc = np.asarray(self.ds["last_candles"])
        self.state = run_common.codec_state(self.ds)
        if self.state["mode"] not in ("return", "logret_close"):
            raise SystemExit(f"artifact codec {self.state['mode']!r}: this script reads a price codec only")
        self.state = {**self.state, "clip": None}      # the realised outcome is never clipped
        self.codec = TARGET_CODECS[self.state["mode"]]()
        self.timeframes = tuple(timeframes)
        key = pd.MultiIndex.from_arrays([self.lc[:, TS_COL].astype(np.int64),
                                         row_coins(self.ds, np.arange(len(self.lc))).astype(str)])
        self.index = pd.Series(np.arange(len(key)), index=key)
        if not self.index.index.is_unique:
            self.index = self.index[~self.index.index.duplicated(keep="first")]

    def rows(self, table: pd.DataFrame) -> np.ndarray:
        ts = pd.DatetimeIndex(table["timestamp"]).asi8
        return self.index.reindex(pd.MultiIndex.from_arrays([ts, table["asset"].astype(str).to_numpy()])).to_numpy()


P_DIR_SOURCES = ("mu", "class")


def prepare(table: pd.DataFrame, real: Realised, variant: str, p_dir: str = "mu"):
    """(table, labels, anchors, last_close, atr) of one stage in one variant, rows without a real outcome dropped."""
    pos = real.rows(table)
    ok = np.isfinite(pos)
    idx = pos[ok].astype(np.int64)
    lc = real.lc[idx]
    ok[ok] = np.isfinite(lc[:, LAST_COLUMN_INDEX["future_close"]]) & (lc[:, LAST_COLUMN_INDEX["last_close"]] > 0)
    tab = table[ok].reset_index(drop=True)
    idx = pos[ok].astype(np.int64)
    ts = pd.DatetimeIndex(tab["timestamp"]).asi8
    for t in TARGET_COLUMNS:
        mu = head_spec("nig_regression", t).output_keys["mu"]
        if mu in tab.columns and variant == "xs":
            tab[mu] = tab[mu] - tab.groupby(ts)[mu].transform("median")
    if p_dir == "mu":
        tab = tab.drop(columns=[head_spec("binary_classification", "close").output_keys["logits"]], errors="ignore")
    lcs = real.lc[idx]
    anchors = flat_run.anchors_by_name(real.lc, idx, TARGET_COLUMNS, real.state)
    labels = {head_spec("nig_regression", t).label_key:
              real.codec.encode(anchor_and_future(lcs, t, real.state), real.state) for t in TARGET_COLUMNS}
    try:
        atr = stage_atr(real.ds, idx, real.timeframes)
    except (ValueError, KeyError):
        atr = None
    return tab, labels, anchors, lcs[:, LAST_COLUMN_INDEX["last_close"]], atr


def battery_table(table: pd.DataFrame, real: Realised, variant: str, p_dir: str = "mu") -> pd.DataFrame:
    tab, labels, anchors, last_close, atr = prepare(table, real, variant, p_dir)
    return to_battery_table(tab, labels, anchors=anchors, last_close=last_close, codec_state=real.state, atr=atr)


def _flat(prefix: str, v, out: dict) -> None:
    if isinstance(v, dict):
        for k, x in v.items():
            _flat(f"{prefix}.{k}" if prefix else str(k), x, out)
    elif isinstance(v, (bool, int, float, str)) or v is None:
        out[prefix] = v


def summary_row(profit: dict) -> dict:
    """The scalar stats and verdict fields of ``profit_json`` (rows / tables and notes left out)."""
    out: dict = {}
    for sec, body in profit.items():
        if not isinstance(body, dict):
            continue
        for field in ("stats", "best", "tradeable", "passed"):
            if field in body:
                _flat(f"{sec}.{field}", body[field], out)
    return out


def run_one(real: Realised, folder: Path, tables: dict, fold: int, seed: int, variant: str, drive: Path,
            p_dir: str) -> dict:
    out = drive / variant / f"fold_{fold:03d}_seed_{seed}"
    done = out / PROFIT_JSON
    if done.is_file():      # resume: a finished fold-seed-variant is read back, not recomputed
        profit = json.loads(done.read_text(encoding="utf-8"))
        return {"fold": fold, "seed": seed, "variant": variant, **profit.get("_meta", {}), **summary_row(profit)}
    t0 = time.time()
    val = battery_table(tables[(fold - 1, seed)], real, variant, p_dir)
    test = battery_table(tables[(fold, seed)], real, variant, p_dir)
    t1 = time.time()
    sections = run_tables(val, test, cost=DEFAULT_COST_PER_SIDE, n_variants=1, out_dir=out)
    meta = {"n_val": len(val), "n_test": len(test), "prep_s": round(t1 - t0, 1),
            "battery_s": round(time.time() - t1, 1)}
    profit = {"cost_per_side": DEFAULT_COST_PER_SIDE, "n_variants": 1, "variant": variant, "p_dir": p_dir,
              "val_fold": fold - 1, "_meta": meta, **profit_json(sections)}
    done.write_text(json.dumps(profit, indent=1, default=float), encoding="utf-8")
    print(f"{folder.name} {variant}: ok {meta}", flush=True)
    return {"fold": fold, "seed": seed, "variant": variant, **meta, **summary_row(profit)}


MAIN = ("profit_close.stats.model (close p_dir).n", "profit_close.stats.model (close p_dir).win",
        "profit_close.stats.model (close p_dir).avg", "profit_close.stats.model (close p_dir).sharpe",
        "profit_close.stats.model (close p_dir).pf", "profit_close.stats.model (close p_dir).ci_lo",
        "profit_close.stats.always up.avg", "profit_close.stats.always down.avg",
        "profit_sigma.stats.sized by 1/sigma.avg",
        "verdict.best.name", "verdict.best.sharpe", "verdict.tradeable", "scorecard_verdict.best",
        "scorecard_verdict.passed")


def _md(df: pd.DataFrame) -> str:
    def cell(v) -> str:
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return "\n".join([head, *("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False))])


def write_summary(rows: list[dict], drive: Path, name: str) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(drive / "summary.csv", index=False)
    lead = ["fold", "seed", "variant", "n_val", "n_test", "prep_s", "battery_s"]
    cols = lead + [c for c in MAIN if c in df.columns]
    lines = [f"# battery_rerun: {name}", "",
             f"{len(df)} fold-seed-variant rows (avg / sharpe / pf: the per-trade net return of the close p_dir "
             "rule on TEST after cost; the CI and every other stat are in summary.csv and battery_profit.json).", "",
             _md(df[cols]) if len(df) else "(no rows)", ""]
    (drive / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artifact")
    ap.add_argument("run_out")
    ap.add_argument("drive_out")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--p-dir", default="mu", choices=P_DIR_SOURCES, help="p_dir from the close mean or the class head")
    ap.add_argument("--timeframes", default="4h", help="input timeframes of the runs (for the ATR); '' = none")
    a = ap.parse_args(argv)
    variants = [v for v in a.variants.split(",") if v]
    if bad := [v for v in variants if v not in VARIANTS]:
        raise SystemExit(f"unknown variants {bad}; known {VARIANTS}")
    run_out, drive = Path(a.run_out), Path(a.drive_out)
    drive.mkdir(parents=True, exist_ok=True)
    real = Realised(a.artifact, [t for t in a.timeframes.split(",") if t])
    tables, folders = {}, {}
    for d in sorted(run_out.glob("fold_*_seed_*")):
        m = FOLD.fullmatch(d.name)
        if m and (d / "test_table.parquet").exists():
            key = (int(m.group(1)), int(m.group(2)))
            tables[key], folders[key] = pd.read_parquet(d / "test_table.parquet"), d
    print(f"{run_out}: {len(tables)} test tables", flush=True)
    rows, errors = [], []
    for fold, seed in sorted(tables):
        if (fold - 1, seed) not in tables:
            print(f"fold {fold} seed {seed}: skipped (no test table of fold {fold - 1})", flush=True)
            continue
        for variant in variants:
            try:
                rows.append(run_one(real, folders[(fold, seed)], tables, fold, seed, variant, drive, a.p_dir))
            except Exception as e:      # one fold-seed must not stop the others
                errors.append(f"fold {fold} seed {seed} {variant}: {type(e).__name__}: {e}")
                traceback.print_exc()
        write_summary(rows, drive, run_out.parent.name + "/" + run_out.name)      # after every fold-seed
    if errors:
        (drive / "ERRORS.txt").write_text("\n".join(errors) + "\n")
    print(f"done: {len(rows)} rows, {len(errors)} errors", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
