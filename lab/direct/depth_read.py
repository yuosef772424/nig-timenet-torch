"""Round DIRECT part 3 (docs/audit/2026-12-22-direct/PREREGISTERED.md): the depth by VALIDATION rank IC, then its book.
``python lab/direct/depth_read.py RUNS CONFIG ARTIFACT GATE.json`` (RUNS: the folder of depth_grid.sh)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ridge_gate import legs, trailing_vol

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.jobs import rolling as job
from nig_timenet_torch.workflow import run_common


def block_ci(x: np.ndarray, block: int = 5, draws: int = 2000) -> np.ndarray:
    rng, n = np.random.default_rng(0), len(x)
    at = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)
    return np.quantile(x[at[:, :n]].mean(axis=1), [0.05, 0.95])


def main() -> None:
    runs, gate = Path(sys.argv[1]), json.loads(Path(sys.argv[4]).read_text())
    val = {}
    for p in sorted(runs.glob("d*_s*/fold_*/best_meta.json")):
        d, s = p.parts[-3].split("_s")
        val[int(d[1:]), int(s), int(p.parts[-2].split("_")[1])] = json.loads(p.read_text())["best"]
    v = pd.Series(val).unstack(1).mean(axis=1).unstack(1)          # depth x fold, seeds averaged
    best = v.mean(axis=1).idxmax()
    limit = v.loc[best].mean() - v.loc[best].std() / v.shape[1] ** 0.5
    depth = int(v.index[v.mean(axis=1) >= limit].min())
    print("VALIDATION rank IC, depth x fold\n", v.round(4).assign(mean=v.mean(axis=1).round(4)).to_string())
    print(f"best {best}, limit {limit:.4f} -> CHOSEN DEPTH {depth}\n")
    c = json.loads(Path(sys.argv[2]).read_text())
    c = {**c.get("config", c), "artifact": sys.argv[3], "device": "cpu", "run_dir": "none"}
    ds = run_common.load_data(job.run_settings(from_dict(job.RollingConfig, c), "0" * 40)).dataset
    lc = ds["last_candles"]
    coin = row_coins(ds, np.arange(len(lc))).astype(str)
    truth = pd.DataFrame({"t": lc[:, 3].astype("int64"), "coin": coin, "r": ds["path_close"][:, 4],
                          "vol": trailing_vol(ds)}).set_index(["t", "coin"])
    rows = []
    for d, s in sorted({k[:2] for k in val}):
        books, ics = [], []
        for f in range(7):
            q = pd.read_parquet(runs / f"d{d}_s{s}" / f"fold_{f:03d}_seed_{s}" / "test_table.parquet")
            j = pd.DataFrame({"t": pd.to_datetime(q["timestamp"]).astype("int64").to_numpy(),
                              "coin": q["asset"].astype(str), "p": q["y_close"]}).join(truth, on=["t", "coin"])
            assert j["r"].notna().all()
            j = j[np.isfinite(j["vol"])]
            k = pd.DataFrame({"p": j["p"], "y": j["r"] / j["vol"]}).groupby(j["t"]).rank()
            ics.append(k.groupby(j["t"]).apply(lambda g: g["p"].corr(g["y"])).mean())
            books.append(legs(j["p"].to_numpy(), j["r"].to_numpy(), j["vol"].to_numpy(), j["t"].to_numpy()))
        net = pd.concat(books)["net"]
        day = net.groupby(net.index.floor("D")).mean()
        ci = block_ci(day.to_numpy()) * 1e4
        per = [b["net"].mean() * 1e4 for b in books]
        rows.append({"depth": d, "seed": s, "test IC": np.mean(ics), "gross bp": pd.concat(books)["gross"].mean() * 1e4,
                     "net bp": net.mean() * 1e4, "ci lo": ci[0], "ci hi": ci[1], "folds>0": sum(x > 0 for x in per),
                     "by fold": " ".join(f"{x:+.0f}" for x in per), "chosen": "<--" if d == depth else ""})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nridge: test IC %.4f, net bp %.1f" % (gate["ic"], np.mean([f["net_bp"] for f in gate["folds"]])))


if __name__ == "__main__":
    main()
