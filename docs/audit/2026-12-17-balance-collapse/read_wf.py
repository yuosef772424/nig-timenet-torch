"""Reader of the BC1 walk-forward (PREREGISTERED.md "Walk-forward"). Usage (on Colab, where the artifact is):
python read_wf.py ARTIFACT_DIR OUT_JSON ARM=RUN_OUT_DIR [ARM=RUN_OUT_DIR ...]

For every arm, fold and seed, from ``fold_<f>_seed_<s>/test_table.parquet`` (the close mean ``y_close``) joined to the
artifact's realised close return by (timestamp, coin):
- lean: share of mu > 0 against the share of the arm's own label > 0 (absolute: the return; relative arms: the
  return minus its timestamp median, or mean for srm, over the table's rows);
- rank IC of mu with the return inside the timestamp; calibration slope of the arm's label (label units) on mu;
- a long-short look: per timestamp, the top 20 % by mu long and the bottom 20 % short, gross = mean return of the
  longs minus the shorts, net = gross - 4 x cost (both legs in and out; cost 0.0008 per side);
and per arm and fold the same on the mean of the seeds' mu per row (H2)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.costs import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.core.schema import LAST_COLUMNS, TS_COL
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.data_io.loading import LoaderSettings, load_dataset
from nig_timenet_torch.stats import metrics

FOLD = re.compile(r"fold_(\d+)_seed_(\d+)")
#: arm -> the per-timestamp centre its relative label subtracts (absolute arms are not listed)
RELATIVE_ARMS = {"sr": "median", "srs": "median", "srm": "mean"}


def realised(artifact: str) -> tuple[pd.Series, float]:
    """The realised close return per (timestamp ns, coin), and the artifact's label scale."""
    ds = load_dataset(LoaderSettings(name=artifact, local_dir="")).dataset
    lc = np.asarray(ds["last_candles"])
    idx = np.arange(len(lc))
    ret = lc[:, LAST_COLUMNS.index("future_close")] / lc[:, LAST_COLUMNS.index("last_close")] - 1.0
    key = pd.MultiIndex.from_arrays([lc[:, TS_COL].astype(np.int64), row_coins(ds, idx).astype(str)])
    return pd.Series(ret, index=key), float(ds["reg_target_scale"])


def _book(ret: np.ndarray, mu: np.ndarray, ts: np.ndarray, share: float = 0.2) -> dict:
    f = pd.DataFrame({"r": ret, "m": mu, "t": ts})
    f["q"] = f.groupby("t")["m"].rank(pct=True)
    g = f.groupby("t")
    gross = (g.apply(lambda d: d.loc[d.q > 1 - share, "r"].mean() - d.loc[d.q <= share, "r"].mean())).dropna()
    return {"gross": float(gross.mean()), "net": float(gross.mean() - 4 * DEFAULT_COST_PER_SIDE),
            "win_share": float((gross > 4 * DEFAULT_COST_PER_SIDE).mean()), "n_ts": int(len(gross))}


def score(tab: pd.DataFrame, rets: pd.Series, scale: float, centre: str | None) -> dict:
    ts = pd.DatetimeIndex(tab["timestamp"]).asi8
    ret = rets.reindex(pd.MultiIndex.from_arrays([ts, tab["asset"].astype(str).to_numpy()])).to_numpy()
    mu = tab["y_close"].to_numpy(np.float64)
    ok = np.isfinite(ret) & np.isfinite(mu)
    ret, mu, ts = ret[ok], mu[ok], ts[ok]
    label = ret - pd.Series(ret).groupby(ts).transform(centre).to_numpy() if centre else ret
    return {"rows": int(ok.sum()), "missing": int((~ok).sum()), "up": float((mu > 0).mean()),
            "up_label": float((label > 0).mean()), "ic": float(metrics.rank_ic(ret, mu, ts)),
            "slope": metrics.calibration_slope(label * scale, mu, ts), "book": _book(ret, mu, ts)}


def main() -> None:
    artifact, out = sys.argv[1], Path(sys.argv[2])
    rets, scale = realised(artifact)
    res = {}
    for spec in sys.argv[3:]:
        arm, run_out = spec.split("=", 1)
        rel = RELATIVE_ARMS.get(arm)
        folds: dict[int, dict[int, pd.DataFrame]] = {}
        for d in sorted(Path(run_out).glob("fold_*_seed_*")):
            if (d / "test_table.parquet").exists():
                f, s = map(int, FOLD.fullmatch(d.name).groups())
                folds.setdefault(f, {})[s] = pd.read_parquet(d / "test_table.parquet")
        rows = []
        for f, seeds in sorted(folds.items()):
            for s, tab in sorted(seeds.items()):
                rows.append({"fold": f, "seed": s, **score(tab, rets, scale, rel)})
            key = ["timestamp", "asset"]
            mean = pd.concat([t[key + ["y_close"]] for t in seeds.values()]).groupby(key, as_index=False).mean()
            rows.append({"fold": f, "seed": "mean", "n_seeds": len(seeds), **score(mean, rets, scale, rel)})
        res[arm] = rows
        print(arm, len(rows), "rows", flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
