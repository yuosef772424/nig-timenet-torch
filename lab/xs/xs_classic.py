"""The old battery (``eval/battery.py``) on a daily cross-section model, as information beside ``xs_battery.py``.
``python lab/xs/xs_classic.py ROOT RUNS OUT`` (the package on PYTHONPATH) writes OUT/classic_<model>.txt.

One row a coin and day of the universe. The model gives only an order, so: ``p_dir`` = its percentile of the day,
``mu`` = (percentile less one half) x a slope fitted on VAL, ``sigma`` = the coin's 60-day volatility over five days,
NOT an opinion of the model. ``y_ret`` = the five-day return over the day's basket. VAL = 2022-24, TEST = 2024-26; the
last five days of VAL are left out because their return ends in TEST."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_battery as T  # noqa: E402
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402


def table(sig: pd.DataFrame, m: dict, uni: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = X.label(m, uni)
    y = y.sub(y.mean(axis=1), axis=0)
    lc = np.log(m["c"])
    cols = {"p_dir": sig.where(uni).rank(axis=1, pct=True), "y_ret": y, "last_ret": lc.diff(),
            "sigma": lc.diff().rolling(60, min_periods=40).std() * B.HOLD ** 0.5}
    f = pd.DataFrame({k: v.loc[T.BOTH].stack(future_stack=True) for k, v in cols.items()}).dropna()
    f.index.names = ["end_time", "coin"]
    f = f.reset_index()
    f["dir_true"], f["step"] = np.sign(f["y_ret"]), 1
    cut = T.SPANS["2024-26"].start
    val = f[f["end_time"] < pd.Timestamp(cut) - B.HOLD * X.DAY].reset_index(drop=True)
    test = f[f["end_time"] >= cut].reset_index(drop=True)
    x = val["p_dir"] - 0.5
    slope = abs(float((x * val["y_ret"]).sum() / (x ** 2).sum()))
    for v in (val, test):
        v["mu"] = (v["p_dir"] - 0.5) * slope
    return val, test


def main() -> None:
    from nig_timenet_torch.eval.battery import full_battery, show
    root, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    m = X.load(root)
    uni = X.universe(m)
    for k in T.HALVES:
        folder, name, ids = T.ARMS[k]
        val, test = table(E.mean_rank(E.seeds(runs / folder, uni, name, ids)), m, uni)
        lines = [f"# {k}: the old battery; mu, p_dir and sigma are derived, see lab/xs/xs_classic.py",
                 f"# VAL {len(val)} rows, TEST {len(test)} rows"]
        for s in full_battery(val, test, B.COST, T.TRIALS, account_books=B.HOLD).values():
            show(s, echo=lines.append)
        (out / f"classic_{k}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(k, *lines[-5:], sep="\n", flush=True)


if __name__ == "__main__":
    main()
