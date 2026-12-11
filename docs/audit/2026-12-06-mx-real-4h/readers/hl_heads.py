"""Round HL (PREREGISTERED.md, "Round HL"): do the high / low heads predict (per fold rank IC of pred_high / pred_low /
the predicted range against the realised ones, against the baseline sigma), and F_asym on the E5 book.
asym of the panel frame is the LAST bar's log(high / close) + log(low / close) (an input, `workflow/panel_report.py`
`_extras`); F_asym uses pred_high + pred_low, the predicted version of the same sum (pred_high >= 0 >= pred_low).
No training. Usage: hl_heads.py OUT [OUT ...]"""
import sys

import numpy as np
from cs_heads import fold_units, keep_book
from cs_heads import main as cs_main

from nig_timenet_torch.stats import metrics


def asym_books(u, side, times):
    """F_asym: long kept when pred_high + pred_low is above its trailing 30-day median over earlier long trades, short
    kept when below it over earlier short trades (O_asym: the other way)."""
    v = (u["pred_high"] + u["pred_low"]).to_numpy(float)
    out = {"F_asym": np.zeros(len(side)), "O_asym": np.zeros(len(side))}
    for sgn in (1.0, -1.0):
        part = np.where(side == sgn, side, 0.0)
        k, o = keep_book(part, v, times, sgn > 0)
        out["F_asym"] += k
        out["O_asym"] += o
    return out


def ic(y, p, ts):
    ok = np.isfinite(y) & np.isfinite(p)
    return metrics.rank_ic(y[ok], p[ok], ts[ok])


def heads_ic(outs):
    wins = {}
    for fold, j, us in fold_units(outs):
        ts = j["time"].to_numpy()
        fh, fl = j["fut_high"].to_numpy(float), j["fut_low"].to_numpy(float)
        for uname, u in us:
            ph, pl = u["pred_high"].to_numpy(float), u["pred_low"].to_numpy(float)
            r_hi, r_lo, r_rng = ic(fh, ph, ts), ic(fl, pl, ts), ic(fh - fl, ph - pl, ts)
            r_sig = ic(fh - fl, u["sigma"].to_numpy(float), ts)
            wins.setdefault(uname, []).append(r_rng > r_sig)
            print(f"  {fold} {uname:6s} IC high {r_hi:+.4f} low {r_lo:+.4f} range {r_rng:+.4f} | sigma vs range "
                  f"{r_sig:+.4f} | range beats sigma {r_rng > r_sig}", flush=True)
    for uname, w in wins.items():
        print(f"== {uname}: predicted range beats sigma on {sum(w)}/{len(w)} folds")


if __name__ == "__main__":
    print("== (a) per-timestamp rank IC of the high / low heads, per fold")
    heads_ic(sys.argv[1:])
    print("== (b) F_asym on E5 (hold 5, maker)")
    cs_main(*sys.argv[1:], extra=(asym_books,), error_map=False)
