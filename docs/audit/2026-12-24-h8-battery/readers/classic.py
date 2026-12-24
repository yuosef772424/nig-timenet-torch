"""The old battery (``eval/battery.py``) on H8TRAIN at the two fees. ``python classic.py ROOT RUNS OUT``. As lab/xs/xs_classic.py: the model gives only an order, so
``p_dir`` = its percentile of the moment, ``mu`` = (percentile less one half) x a slope fitted on VAL, ``sigma`` = the coin's 60-day volatility, none of them an opinion of
the model. ``y_ret`` = the 8 h return over the basket. VAL = 2022-24, TEST = 2024-26."""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_battery as T  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402

FEES, G = {"0": 0.0, "016": 0.0008}, {}


def one(name: str) -> str:
    from nig_timenet_torch.eval.battery import full_battery, show
    lines = [f"# H8TRAIN, the old battery, fee a side {FEES[name] * 100:.2f} %; mu, p_dir and sigma are derived, see classic.py", f"# VAL {len(G['val'])} rows, TEST {len(G['test'])} rows"]
    for s in full_battery(G["val"], G["test"], FEES[name], T.TRIALS, account_books=1).values():
        show(s, echo=lines.append)
    text = "\n".join(lines) + "\n"
    (Path(sys.argv[3]) / f"classic_fee_{name}.txt").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    m, uni = H.grid(H.bars(sys.argv[1]), sys.argv[1])
    sig, y, lc = E.seeds(Path(sys.argv[2]), uni, "master", (2,))[0], H.label(m, uni), np.log(m["c"])
    cols = {"p_dir": sig, "y_ret": y.sub(y.mean(axis=1), axis=0), "last_ret": lc.diff(), "sigma": lc.diff().rolling(180, min_periods=120).std()}
    f = pd.DataFrame({k: v.loc[T.BOTH].stack(future_stack=True) for k, v in cols.items()}).dropna()
    f.index.names = ["end_time", "coin"]
    f = f.reset_index()
    f["dir_true"], f["step"] = np.sign(f["y_ret"]), 1
    cut = pd.Timestamp(T.SPANS["2024-26"].start)
    val, test = f[f["end_time"] < cut - H.STEP].reset_index(drop=True), f[f["end_time"] >= cut].reset_index(drop=True)
    x = val["p_dir"] - 0.5
    slope = abs(float((x * val["y_ret"]).sum() / (x ** 2).sum()))
    for v in (val, test):
        v["mu"] = (v["p_dir"] - 0.5) * slope
    G.update(val=val, test=test)
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2, mp_context=get_context("fork")) as ex:
        for t in ex.map(one, FEES):
            print("\n".join(t.split("\n")[-14:]), flush=True)


if __name__ == "__main__":
    main()
