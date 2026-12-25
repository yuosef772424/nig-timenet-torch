"""Round LOSS080, part B (../PREREGISTERED.md): one side of MASTER or MANY with the market taken out by an opposite trade.
``python docs/audit/2026-12-25-loss080/readers/hedge_read.py CACHE.pkl MASTER_DIR MANY_DIR`` from the repository root.
% of the side's own trade; the hedge needs capital of its own (its size is printed as beta)."""
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers"]
import bad_read as Q  # noqa: E402


def betas(m: dict, uni: pd.DataFrame, on: pd.Series, window: int = 60) -> pd.DataFrame:
    r = np.log(m["c"]).diff()
    least = window * 2 // 3
    return r.rolling(window, min_periods=least).cov(on).div(on.rolling(window, min_periods=least).var(), axis=0).where(uni)


def main() -> None:
    c = pd.read_pickle(sys.argv[1])
    m, uni, days = c["m"], c["uni"], c["buy"].index
    gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
    ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
    r = np.log(m["c"]).diff()
    beta = {"HEDGE-ALL": betas(m, uni, r.where(uni).mean(axis=1)).loc[days], "HEDGE-BTC": betas(m, uni, r["BTCUSDT"]).loc[days]}
    px, fund = m["px"]["BTCUSDT"], m["fund"]["BTCUSDT"].fillna(0)
    move = (100 * (px.shift(-Q.H) / px - 1)).loc[days]
    paid = (100 * fund.rolling(Q.H).sum().shift(-Q.H + 1)).loc[days]
    btc = {"buy": move - paid - 0.16, "sell": -move + paid - 0.16}
    out, half = {}, {}
    for name, folder in zip(("MASTER", "MANY"), sys.argv[2:4], strict=True):
        sig = Q.scores(folder, uni)[0].loc[days]
        every = dict(zip(("buy", "sell"), Q.picks(sig, ok, risk, 100), strict=True))
        for side, on in zip(("buy", "sell"), Q.picks(sig, ok, risk, 10), strict=True):
            other = "sell" if side == "buy" else "buy"
            bare = gain[side].where(on).mean(axis=1)
            legs = {"bare": (0 * bare, 0 * bare), "HEDGE-ALL": (beta["HEDGE-ALL"].where(on).mean(axis=1), gain[other].where(every[other]).mean(axis=1)),
                    "HEDGE-BTC": (beta["HEDGE-BTC"].where(on).mean(axis=1), btc[other])}
            for k, (b, leg) in legs.items():
                x = (bare + b * leg).dropna()
                runs, (share, longest) = Q.runs(x), Q.in_runs(x)
                out[name, side, k] = {"beta": b.mean(), "net": x.mean(), **{h: x.loc[s].mean() for h, s in Q.HALVES.items()}, "spread": x.std(),
                                      "days lost %": 100 * (x < 0).mean(), "in runs of 5+ %": share, "longest": longest, "worst run": runs["sum"].min(),
                                      "worst day": x.min(), "corr. with all buys": x.corr(gain["buy"].where(every["buy"]).mean(axis=1))}
    t = pd.DataFrame(out).T
    print(t.round(2).to_string())
    for k in ("HEDGE-ALL", "HEDGE-BTC"):
        good = [t.loc[(n, s, k), "worst run"] > t.loc[(n, s, "bare"), "worst run"] / 2 and min(t.loc[(n, s, k), h] for h in Q.HALVES) > 0
                for n in ("MASTER", "MANY") for s in ("buy", "sell")]
        print(k, "SOLVES" if all(good) else "does not solve", good)


if __name__ == "__main__":
    main()
