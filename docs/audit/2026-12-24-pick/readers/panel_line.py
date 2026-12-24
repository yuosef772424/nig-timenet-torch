"""The buying line of PANEL's own rule for the phone desk (owner 2026-12-24): the 90th percentile of the validation forecasts of
``panel-rolling-001`` fold 6, each seed alone. ``python panel_line.py ROOT TABLES`` from ``apps/xs-trader`` (ROOT: ``raw4h`` and ``fund``; TABLES:
``panel_all.parquet``, the recorded TEST rows of all folds, and ``panel0_test`` / ``panel1_test.parquet``, those of fold 6).

The recorded validation table is too large for the Drive connector, so it is forecast again from the raw candles: the last 15 % of the
train window (ends 2025-01-30 08:00 .. 2025-12-14 20:00), the coins that the recorded rows hold at each moment (JASMY and WOO, new in fold 5,
all the time). Check: fold 6 as an account against ``panel_long_audit.json`` of the session that audited the rule."""
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [".", "../../src"]
from app import older as O  # noqa: E402

from nig_timenet_torch.eval import account as A  # noqa: E402

ROOT, TABLES, STEP = Path(sys.argv[1]), Path(sys.argv[2]), pd.Timedelta("4h")
ENDS = pd.date_range("2025-01-30 08:00", "2025-12-14 20:00", freq=STEP)


def there() -> pd.DataFrame:
    a = pd.read_parquet(TABLES / "panel_all.parquet", columns=["end_time", "coin"])
    p = a[a["end_time"] <= ENDS[-1]].assign(v=1.0).pivot(index="end_time", columns="coin", values="v").reindex(ENDS)
    p = p.fillna(0.0).mask(p.isna().all(axis=1)).ffill().fillna(0.0)
    p[["JASMYUSDT", "WOOUSDT"]] = 1.0
    return p > 0


def forecasts(part: list[int]) -> pd.DataFrame:
    p, net, x, out = there(), O.load()[0], {}, []
    for c in p.columns:
        r = pd.read_parquet(ROOT / "raw4h" / f"{c}.parquet", columns=["t", "h", "l", "c"]).drop_duplicates("t").sort_values("t")
        gap = np.r_[0, np.cumsum(np.diff(r["t"]) != 4 * 3600_000)]  # one number a whole stretch
        x[c] = (r["t"].to_numpy() + 4 * 3600_000, np.log(r[["h", "l", "c"]].to_numpy()[1:] / r["c"].to_numpy()[:-1, None]).astype(np.float32), gap)
    for k in part:
        e, names, w = ENDS[k].value // 10**6, [], []
        for c in p.columns[p.iloc[k]]:
            t, move, gap = x[c]
            i = int(np.searchsorted(t, e))
            if i < len(t) and t[i] == e and i > O.BARS + O.WARM and gap[i] == gap[i - O.BARS - O.WARM]:
                names.append(c)
                w.append(move[i - O.BARS:i])
        w = np.stack(w)
        out.append(pd.DataFrame({"coin": names, "m0": O.forecast(w, net["panel0"]), "m1": O.forecast(w, net["panel1"])}))
    return pd.concat(out)


def funding(coins, index):
    out = {}
    for c in coins:
        f = pd.read_parquet(ROOT / "fund" / f"{c}.parquet")
        t = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms").dt.round("h").dt.ceil("4h")
        out[c] = f["last_funding_rate"].astype(float).groupby(t.to_numpy()).sum()
    f = pd.DataFrame(out).reindex(index=pd.date_range(index[0], index[-1] + 3 * STEP, freq=STEP), columns=coins).fillna(0.0)
    return (f.shift(-1) + f.shift(-2)).reindex(index)


def main() -> None:
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex:
        v = pd.concat(ex.map(forecasts, [p.tolist() for p in np.array_split(np.arange(len(ENDS)), 4)]))
    line = [float(np.quantile(v[c], 0.9)) for c in ("m0", "m1")]
    print(f"validation rows {len(v)} (recorded 170234), lines {line[0]:.6f} {line[1]:.6f}, in the desk {O.LINES}")
    for s, was in ((0, -2.787), (1, -3.926)):
        t = pd.read_parquet(TABLES / f"panel{s}_test.parquet", columns=["end_time", "coin", "mu", "y_ret"])
        r, mu = (t.pivot(index="end_time", columns="coin", values=k).sort_index() for k in ("y_ret", "mu"))
        eq = A.account_curve((mu >= line[s]) / 101, r - funding(list(r.columns), r.index), 0.0008, 2, STEP)
        print(f"seed {s}: fold 6 as an account {100 * (eq.iloc[-1] - 1):+.2f} % (recorded {was:+.2f} %)")


if __name__ == "__main__":
    main()
