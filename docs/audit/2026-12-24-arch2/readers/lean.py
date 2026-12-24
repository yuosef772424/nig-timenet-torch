"""Round ARCH2: the jump part and the lean against volatility of each arm, and MASTER with the day's linear part in the
volatility rank taken out of its frozen scores. ``python lean.py ROOT NAME=FOLDER:ARM:SEEDS ...``, MASTER first."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_read as A  # noqa: E402
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402


def main() -> None:
    root, *arms = sys.argv[1:]
    m, uni, y = A.daily(root)
    ret = m["px"].shift(-1) / m["px"] - 1
    over = ret.sub(ret.where(uni).mean(axis=1), axis=0).fillna(0.0)
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(uni).rank(axis=1, pct=True)
    ens = {}
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        ens[name] = E.mean_rank([A.scores(Path(folder), arm, int(s), uni, "ALL") for s in ids.split(",")])
    ref = next(iter(ens))
    s = ens[ref]
    v = vol.where(s.notna())
    v = v.sub(v.mean(axis=1), axis=0)
    c = s.where(v.notna())
    slope = (c.sub(c.mean(axis=1), axis=0) * v).sum(axis=1) / (v * v).sum(axis=1)
    ens[f"{ref} less vol"] = c - v.mul(slope, axis=0)
    w = {n: B.weights(e, m, uni) for n, e in ens.items()}
    net = {n: B.pnl(v, m)["net"] for n, v in w.items()}
    rows = {n: {} for n in ens}
    for span in ("E", "J", "ALL"):
        k = slice(*A.SPAN[span])
        for n, e in ens.items():
            x = net[n].loc[k]
            rows[n] |= {f"{span} net": x.mean() * 100, f"{span} sharpe": x.mean() / x.std() * 365 ** 0.5,
                        f"{span} ic": B.rank_ic(e, y).loc[k].mean(),
                        f"{span} jump": J.jump_part(w[n], over).loc[k].mean(),
                        f"{span} corr vol": B.rank_ic(e, vol).loc[k].mean()}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
