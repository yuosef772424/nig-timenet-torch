"""Re-read the owner's TF battery tables (main.ipynb run_battery(...)['val' / 'test'], saved as parquet) the strict way.
Usage: python check_tables.py VAL.parquet TEST.parquet OUT_DIR [--mirror-col NAME]

The owner's samples come in pairs (a window and its mirrored copy, 16 bars apart between windows). Reads:
1. pairs: rows sharing (coin, end_time); with --mirror-col the copy is known, else a pair is two rows with opposite
   y_ret, and the report says how many rows pair up and how many are left.
2. the battery (workflow.battery_run.run_tables, cost 0.08 % a side) on ALL rows and on the REAL rows only (the
   mirrored copies dropped: they are not tradable, and their labels are the real labels negated).
3. IC(mu, y_ret) month by month over VAL then TEST (pooled Spearman and within end_time), on real rows: when and how
   often the sign flips.
4. mirror consistency on the pairs: share of pairs where sign(mu_real) = -sign(mu_mirror), corr(mu, -mu_m), and the
   direction accuracy of the real row on consistent vs inconsistent pairs (with the base rate of each subset)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow.battery_run import render, run_tables


def split_pairs(df: pd.DataFrame, mirror_col: str | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(real rows, mirror rows aligned to them, counts). ``mirror_col`` "order": rows 2k (real) and 2k + 1 (its mirror)
    are a pair (the owner's tables: every adjacent pair is an exact log mirror, the first row the real one)."""
    if mirror_col == "order":
        if len(df) % 2 or not (df["end_time"].values[0::2] == df["end_time"].values[1::2]).all():
            raise ValueError("order pairing needs adjacent rows of the same end_time")
        real, mir = df.iloc[0::2].reset_index(drop=True), df.iloc[1::2].reset_index(drop=True)
        return real, mir, {"rows": int(len(df)), "real": int(len(real)), "paired_mirror": int(len(mir)),
                           "mirror_col": "order (row 2k real, 2k + 1 its mirror)"}
    if mirror_col:
        m = df[mirror_col].astype(bool)
        real, mir = df[~m], df[m]
    else:
        key = ["coin", "end_time"]
        g = df.groupby(key)["y_ret"]
        n = g.transform("size")
        two = df[n == 2].copy()
        two["_rank"] = two.groupby(key).cumcount()
        a, b = two[two._rank == 0].set_index(key), two[two._rank == 1].set_index(key)
        b = b.reindex(a.index)
        opposite = np.isclose(a["y_ret"].to_numpy(), -b["y_ret"].to_numpy(), rtol=1e-4, atol=1e-7)
        # which one is real cannot be told from the table alone: the row with the larger p_dir index is NOT used;
        # the first of each pair is taken as "real" and the report flags that the choice is arbitrary
        real, mir = a[opposite].reset_index(), b[opposite].reset_index()
    mir = mir.set_index(["coin", "end_time"]).reindex(pd.MultiIndex.from_frame(real[["coin", "end_time"]]))
    counts = {"rows": int(len(df)), "real": int(len(real)), "paired_mirror": int(mir["mu"].notna().sum()),
              "mirror_col": mirror_col or "(inferred: first row of each opposite-label pair; arbitrary)"}
    return real.reset_index(drop=True), mir.reset_index(drop=True), counts


def monthly_ic(df: pd.DataFrame, stage: str) -> list[dict]:
    t = pd.to_datetime(df["end_time"])
    rows = []
    for month, part in df.groupby(t.dt.to_period("M")):
        if len(part) < 200:
            continue
        rows.append({"stage": stage, "month": str(month), "n": int(len(part)),
                     "ic_pooled": float(metrics.rank_ic(part["y_ret"].to_numpy(), part["mu"].to_numpy())),
                     "ic_xs": float(metrics.rank_ic(part["y_ret"].to_numpy(), part["mu"].to_numpy(),
                                                    pd.to_datetime(part["end_time"]).astype("int64").to_numpy())),
                     "share_up_pred": float((part["p_dir"] > 0.5).mean()),
                     "share_up_true": float((part["y_ret"] > 0).mean())})
    return rows


def consistency(real: pd.DataFrame, mir: pd.DataFrame) -> dict:
    ok = mir["mu"].notna().to_numpy()
    r, m = real[ok], mir[ok]
    cons = np.sign(r["mu"].to_numpy()) == -np.sign(m["mu"].to_numpy())
    up = r["y_ret"].to_numpy() > 0
    call = r["p_dir"].to_numpy() > 0.5

    def acc(sel):
        return {"n": int(sel.sum()), "acc": float((call[sel] == up[sel]).mean()) if sel.any() else None,
                "base_up": float(up[sel].mean()) if sel.any() else None}
    return {"pairs": int(ok.sum()), "consistent_share": float(cons.mean()),
            "corr_mu_neg_mirror": float(np.corrcoef(r["mu"], -m["mu"])[0, 1]),
            "all": acc(np.ones_like(cons)), "consistent": acc(cons), "inconsistent": acc(~cons)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("val"), ap.add_argument("test"), ap.add_argument("out")
    ap.add_argument("--mirror-col", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val, test = pd.read_parquet(a.val), pd.read_parquet(a.test)
    res = {}
    (out / "battery_all_rows.txt").write_text(render(run_tables(val, test)))
    (rv, mv, cv), (rt, mt, ct) = split_pairs(val, a.mirror_col), split_pairs(test, a.mirror_col)
    res["pairs"] = {"val": cv, "test": ct}
    (out / "battery_real_rows.txt").write_text(render(run_tables(rv, rt)))
    res["monthly_ic_real"] = monthly_ic(rv, "val") + monthly_ic(rt, "test")
    res["consistency"] = {"val": consistency(rv, mv), "test": consistency(rt, mt)}
    (out / "check.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
