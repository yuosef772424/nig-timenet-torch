import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/home/user/nig-timenet-torch/lab/xs")
import numpy as np, pandas as pd, xs_book as B, xs_data as X, xs_run as R
S = "/tmp/claude-0/s/626510371215/scratchpad/"; m = X.load(S + "wideroot"); uni = X.universe(m); y = X.label(m, uni); lc = np.log(m["c"])
F = {"FUND30": m["fund"].shift(2).rolling(30).mean(), "FUND7": m["fund"].shift(2).rolling(7).mean(), "MOM85": lc - lc.shift(85), "MOM30": lc - lc.shift(30), "TAKER7": (m["tbq"] / m["qv"].where(m["qv"] > 0)).rolling(7).mean()}
out = {}
for k, s in F.items():
    for n, sp in (("2022-24", R.EARLY), ("2024-26", R.JUDGED)):
        o = B.read(s, m, uni, y, *sp); out[k, n] = {a: o[a] for a in ("ic", "gross_%/day", "fund", "net_%/day", "ci_lo", "ci_hi", "sr_year", "maxdd_%", "q_pos", "beta")}
print(pd.DataFrame(out).T.to_string(float_format=lambda v: f"{v:.3f}"))
