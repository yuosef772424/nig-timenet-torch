"""Token-LM check report: does a run's distribution deserve trust? (calibration, per-fold stability, controls)

PURPOSE: The check beside the battery for a token-LM run: per fold the rank IC with its day-block CI, the coverage
    of the stated sd, ECE / Brier of p_dir, the cross entropy against uniform, and the shuffled / reversal controls.
TAGS: check report, token lm, trust, calibration, coverage, cross entropy, shuffled control, per fold stability
PITFALLS: reads the ADAPTER table (return units, relative for z / z5 / policy runs), not the lab's token space: the
    coverage of a run whose mu / sd are scaled by a causal dispersion is a check of that scaling too; the cross
    entropy needs the saved ``lp`` column (policy runs and the TOKH5 run have none: the line says so); ECE here is the
    equal-width ``stats.metrics.ece`` (the chicks trust report's quantile ECE differs); a CI that contains 0 is
    "not informative", never "no edge"; every threshold in the verdict lines is written in the report itself.
SOURCE: new (owner 2026-12-12); metrics from stats.metrics (rule C2), the day block from eval.day_blocks

The per-fold IC is the mean over timestamps of the within-timestamp Spearman of mu against y_ret (the lab's IC1 for a
1-bar hold). Controls on the same rows: ``mu`` shuffled inside each timestamp (seed 0) and ``-last_ret`` (a reversal
rule that needs no model). The trust line asks three questions: is the IC's day-block CI above 0, does the 68 % band
(mu +- sd) cover 60-76 %, is the ECE of p_dir below 0.03.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from nig_timenet_torch.eval.day_blocks import calendar_day, day_blocks
from nig_timenet_torch.stats import metrics

__all__ = ["check_report", "check_numbers", "COVER_LO", "COVER_HI", "ECE_MAX", "UNIFORM_CE"]

UNIFORM_CE = math.log(1000)      # the lab's 1000 quantile tokens: a model that knows nothing scores this
COVER_LO, COVER_HI = 0.60, 0.76  # the 68 % band must cover about 68 %
ECE_MAX = 0.03
Z68 = 1.0


def _shuffled_within(values: np.ndarray, groups: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = values.copy()
    for ix in np.split(np.argsort(groups, kind="stable"), np.unique(groups, return_index=True)[1][1:]):
        out[ix] = rng.permutation(values[ix])
    return out


def _ic_block(y, p, t) -> tuple[float, float, float, int]:
    """(mean IC, lo, hi, groups): per-timestamp Spearman terms, CI over 5-day blocks."""
    keys, vals = metrics.group_rank_ics(y, p, t)
    if len(vals) < 2:
        return float("nan"), float("nan"), float("nan"), len(vals)
    blocks = day_blocks(calendar_day(pd.to_datetime(keys)), 5)
    m, lo, hi = metrics.block_bootstrap_ci(vals, blocks)
    return m, lo, hi, len(vals)


def _fold_line(g: pd.DataFrame, lp: pd.Series | None) -> dict:
    y, mu, sd = g["y_ret"].to_numpy(), g["mu"].to_numpy(), g["sigma"].to_numpy()
    t = g["end_time"].to_numpy()
    m, lo, hi, n = _ic_block(y, mu, t)
    ctrl_shuf = metrics.rank_ic(y, _shuffled_within(mu, t), t)
    ctrl_rev = metrics.rank_ic(y, -g["last_ret"].to_numpy(), t)
    up = (y > 0).astype(float)
    return {"rows": len(g), "ic": m, "lo": lo, "hi": hi, "shuf": ctrl_shuf, "rev": ctrl_rev,
            "cov68": metrics.interval_coverage(y, mu - Z68 * sd, mu + Z68 * sd),
            "cov95": metrics.interval_coverage(y, mu - 1.96 * sd, mu + 1.96 * sd),
            "ece": metrics.ece(up, g["p_dir"].to_numpy()), "brier": metrics.brier(up, g["p_dir"].to_numpy()),
            "ce": float(-lp.mean()) if lp is not None else float("nan"),
            "spread": metrics.spearman(sd, np.abs(y))}


def _pooled_trust(line: dict) -> str:
    informative = bool(line["lo"] > 0)
    covered = COVER_LO <= line["cov68"] <= COVER_HI
    calibrated = bool(line["ece"] < ECE_MAX)
    return (f"informative (IC CI above 0): {'yes' if informative else 'NO'} | 68% band covers "
            f"{line['cov68']:.1%} (want {COVER_LO:.0%}-{COVER_HI:.0%}): {'yes' if covered else 'NO'} | "
            f"ECE {line['ece']:.4f} (< {ECE_MAX}): {'yes' if calibrated else 'NO'}")


def check_numbers(preds: pd.DataFrame, table: pd.DataFrame) -> dict:
    """The numbers of the check: ``folds`` (fold -> line), ``pooled`` (the same over all rows) and ``has_lp``."""
    if "fold" not in table.columns:
        raise ValueError("check_numbers needs the adapter table with its fold column")
    lp = None
    if "lp" in preds.columns:
        key = preds[["time", "coin", "fold", "lp"]].rename(columns={"time": "end_time"})
        table = table.merge(key, on=["end_time", "coin", "fold"], how="left")
        lp = table["lp"]
    folds = {int(f): _fold_line(g, g["lp"] if lp is not None else None) for f, g in table.groupby("fold")}
    return {"folds": folds, "pooled": _fold_line(table, lp), "has_lp": lp is not None, "rows": len(table)}


def check_report(preds: pd.DataFrame, table: pd.DataFrame, *, name: str, kind: str) -> str:
    """The check text of one run: ``preds`` the pooled saved predictions (with ``fold``), ``table`` the adapter table
    (``run_battery_table`` output, with ``fold``)."""
    num = check_numbers(preds, table)
    lines, pooled = num["folds"], num["pooled"]
    out = [f"# check report: {name}  kind={kind}  rows={num['rows']}  folds={sorted(lines)}",
           f"# uniform cross entropy {UNIFORM_CE:.4f} nats (1000 tokens); IC = mean over timestamps of the "
           "within-timestamp rank correlation of mu with the realised return",
           "# fold  rows      IC     [95% day-block CI]   shuffled  reversal  cov68  cov95   ECE   Brier   CE   "
           " spread~|y|"]
    for f, L in lines.items():
        out.append(f"  {f:>3d} {L['rows']:>8d} {L['ic']:+.4f} [{L['lo']:+.4f}, {L['hi']:+.4f}]   {L['shuf']:+.4f}   "
                   f"{L['rev']:+.4f}  {L['cov68']:.3f}  {L['cov95']:.3f}  {L['ece']:.4f} {L['brier']:.4f} "
                   f"{L['ce']:.4f}   {L['spread']:+.3f}")
    out.append(f"  all {pooled['rows']:>8d} {pooled['ic']:+.4f} [{pooled['lo']:+.4f}, {pooled['hi']:+.4f}]   "
               f"{pooled['shuf']:+.4f}   {pooled['rev']:+.4f}  {pooled['cov68']:.3f}  {pooled['cov95']:.3f}  "
               f"{pooled['ece']:.4f} {pooled['brier']:.4f} {pooled['ce']:.4f}   {pooled['spread']:+.3f}")
    out.append(f"folds with IC > 0: {sum(1 for L in lines.values() if L['ic'] > 0)} / {len(lines)}; folds whose CI is "
               f"above 0: {sum(1 for L in lines.values() if L['lo'] > 0)} / {len(lines)}")
    if not num["has_lp"]:
        out.append("cross entropy: not saved by this run (no lp column); the CE column is nan")
    else:
        out.append(f"cross entropy {pooled['ce']:.4f} against uniform {UNIFORM_CE:.4f}: "
                   f"{'below' if pooled['ce'] < UNIFORM_CE else 'NOT below'} "
                   "(a model that knows nothing scores uniform)")
    out.append("trust: " + _pooled_trust(pooled))
    out.append("reading: a shuffled mu must score ~0 (the leakage canary); the reversal column is what a rule with no "
               "model scores; compare the IC with both before calling it skill")
    return "\n".join(out) + "\n"
