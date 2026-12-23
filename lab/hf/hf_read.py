"""HF1 failure reading (rule C7) of A + C on the development quarters: python lab/hf/hf_read.py RAW OUT H [SEED]."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hf_data as D  # noqa: E402
import hf_run as R  # noqa: E402
import hf_sim as X  # noqa: E402


def table(t: pd.DataFrame, by) -> pd.DataFrame:
    g = t.groupby(by, observed=True)
    out = pd.DataFrame({"n": g.size(), "hit": g["net"].apply(lambda z: (z > 0).mean()),
                        "gross_bp": g["gross"].mean() * 1e4,
                        "net_bp": g["net"].mean() * 1e4, "taker_gross_bp": g["tg1"].mean() * 1e4})
    # a t-value on day sums, because trades of one day move together
    day = t.assign(day=t["time"].dt.normalize()).groupby([by, "day"], observed=True)["net"].mean()
    s = day.groupby(level=0, observed=True)
    out["t_net"] = s.mean() / (s.std() / np.sqrt(s.size()))
    return out.round(2)


def main() -> None:
    raw, out, h = sys.argv[1:4]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    p = R.Panel(raw, h, holdout=False)
    cand = R.candidates(p, np.load(Path(out) / f"score_{h}_s{seed}.npy"), X.JUDGED)
    d = R.judge(p, cand, seed)
    d.drop(columns="q").to_parquet(Path(out) / f"judged_{h}_s{seed}.parquet")
    te = d[d["part"] == "test"]
    miss = te[~te["filled"]]
    print(f"== {h}: candidates {len(te)}, filled {te['filled'].mean():.3f}; taker gross (5 min late) of the filled "
          f"{te.loc[te['filled'], 'tg1'].mean() * 1e4:.2f} bp, of the missed {miss['tg1'].mean() * 1e4:.2f} bp")
    print("coverage: the cut-off for N trades a day, fitted on the quarter before")
    rows = {}
    for n in (1, 2, 5, 10, 20):
        R.PER_DAY = float(n)
        t = R.book(d)
        s = R.summary(t, p)
        rows[n] = {k: s[k] for k in ("trades_day", "gross_bp", "net_bp", "taker_gross_bp", "delay_gross_bp", "hit",
                                     "win_loss", "day_mean_pct", "ci_lo", "ci_hi", "sr_day", "q_pos")}
    print(pd.DataFrame(rows).T.round(3).to_string())
    R.PER_DAY = 10.0
    t = R.book(d)
    col = p.names.index
    row = (t["r"].to_numpy(), t["j"].to_numpy())

    def at(name: str) -> np.ndarray:
        return p.x[(*row, col(name))]

    t = t.assign(coin=[D.COINS[j][:-4] for j in t["j"]], year=t["time"].dt.year, hour4=t["time"].dt.hour // 4 * 4,
                 weekend=t["time"].dt.day_of_week >= 5, vol=pd.qcut(t["sigma"], 5, labels=False),
                 judge=pd.qcut(t["s"], 5, labels=False),
                 trend=np.where(t["side"] * at("rel_24h") > 0, "with 24 h", "against 24 h"),
                 last=np.where(t["side"] * at("rel_1h") > 0, "with 1 h", "against 1 h"),
                 flow=np.where(t["side"] * at("rflow_1h") > 0, "with flow", "against flow"),
                 market=pd.cut(at("mkt_24h"), [-np.inf, -0.7, 0.7, np.inf], labels=["down", "flat", "up"]))
    for by in ("side", "year", "judge", "vol", "kind", "trend", "last", "flow", "market", "hour4", "weekend", "coin"):
        print(f"\nby {by}\n" + table(t, by).to_string())
    print("\nworst\n" + t.nsmallest(12, "net")[["time", "coin", "side", "gross", "net", "kind"]].to_string(index=False))


if __name__ == "__main__":
    main()
