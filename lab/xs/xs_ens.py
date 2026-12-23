"""Round MASTERENS, step 1 (docs/audit/2026-12-22-masterens/PREREGISTERED.md): the mean of the daily percentile ranks of
MASTER seeds 2 to 5, by the registered rules. ``python lab/xs/xs_ens.py ROOT RUNS`` (RUNS holds ``early`` and
``judged``). Refuses to read anything before all four seeds have all sixteen quarters."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_read  # noqa: E402
import xs_run as R  # noqa: E402

SEEDS = (2, 3, 4, 5)


def mean_rank(ranks: list[pd.DataFrame]) -> pd.DataFrame:
    """The mean of the seeds' daily percentile ranks; a coin counts only where every seed scored it."""
    return sum(ranks) / len(ranks)


def seeds(runs: Path, uni: pd.DataFrame) -> list[pd.DataFrame]:
    parts = [xs_read.gpu_arms(runs / k, uni.index, uni.columns) for k in ("early", "judged")]
    missing = [(k, s) for k, p in zip(("early", "judged"), parts, strict=True) for s in SEEDS
               if f"MASTER_S{s}" not in p]
    if missing:
        raise SystemExit(f"not complete, nothing is read: {missing}")
    whole = [parts[0][f"MASTER_S{s}"].combine_first(parts[1][f"MASTER_S{s}"]) for s in SEEDS]
    return [s.where(uni).rank(axis=1, pct=True) for s in whole]


def line(net: pd.Series) -> dict:
    eq, q = (1 + net).cumprod(), net.groupby(net.index.to_period("Q")).sum()
    lo, hi = B.block_ci(net.to_numpy())
    return {"net": net.mean() * 100, "lo": lo * 100, "hi": hi * 100, "sr_year": net.mean() / net.std() * 365 ** 0.5,
            "maxdd": (1 - eq / eq.cummax()).max() * 100, "q": int((q > 0).sum())}


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    y = X.label(m, uni)
    early, judged, both = slice(*R.EARLY), slice(*R.JUDGED), slice(R.EARLY[0], R.JUDGED[1])
    one = seeds(Path(sys.argv[2]), uni)
    _, _, _, x, _ = R.prepare(sys.argv[1], Path("."))
    ridge = pd.DataFrame(R.ridge_signal(x, R.cs_z(y), uni, y.index), y.index, y.columns)
    del x
    sig = {"ENS": mean_rank(one), **{f"seed {s}": o for s, o in zip(SEEDS, one, strict=True)},
           **{f"without {s}": mean_rank([o for t, o in zip(SEEDS, one, strict=True) if t != s]) for s in SEEDS},
           "RIDGE": ridge, **R.rules(m)}
    w = {k: B.weights(s, m, uni) for k, s in sig.items()}
    net = {k: B.pnl(v, m)["net"] for k, v in w.items()}
    fmt = {"float_format": lambda v: f"{v:.3f}"}
    t = {n: pd.DataFrame({k: line(v.loc[s]) for k, v in net.items()}).T
         for n, s in (("E 2022-24", early), ("J 2024-26", judged), ("FOUR YEARS", both))}
    for n, v in t.items():
        print(f"\n{n}\n" + v.to_string(**fmt), flush=True)
    ens, refs = w["ENS"], ["RIDGE", "REV5", "MOM30", "LOWVOL", "CARRY"]
    basket = (m["px"].shift(-1) / m["px"] - 1).where(uni).mean(axis=1)
    beta = {n: np.polyfit(basket.loc[s].reindex(net["ENS"].loc[s].index), net["ENS"].loc[s], 1)[0]
            for n, s in (("E", early), ("J", judged), ("both", both))}
    coin = (ens * (m["px"].shift(-1) / m["px"] - 1).fillna(0.0) - ens * m["fund"]).loc[both].sum()
    qv = m["qv"].rolling(30, min_periods=25).median().where(uni)
    liquid = B.pnl(B.weights(sig["ENS"], m, uni & qv.ge(qv.median(axis=1), axis=0)), m)["net"].loc[both].mean() * 100
    dear = B.pnl(ens, m, 0.0015)["net"].loc[both].mean() * 100
    a, b, f = t["E 2022-24"]["net"], t["J 2024-26"]["net"], t["FOUR YEARS"]
    crowd = coin.abs().max() / abs(coin.sum())
    rules = {
        "1a net > 0 on E and on J": a["ENS"] > 0 and b["ENS"] > 0,
        f"1b net at 0.15 % over four years > 0 ({dear:+.3f})": dear > 0,
        "2a CI90 of the four years > 0": f.loc["ENS", "lo"] > 0,
        f"2b at least 11 of 16 quarters ({f.loc['ENS', 'q']:.0f})": f.loc["ENS", "q"] >= 11,
        "2c Sharpe above every reference": f.loc["ENS", "sr_year"] > f.loc[refs, "sr_year"].max(),
        "3 each mean without one seed > 0 on E and on J": all(min(a[f"without {s}"], b[f"without {s}"]) > 0
                                                              for s in SEEDS),
        f"4a |beta| < 0.10 ({', '.join(f'{k} {v:+.3f}' for k, v in beta.items())})":
            max(map(abs, beta.values())) < 0.10,
        f"4b top coin <= 15 % of the sum ({crowd:.3f} {coin.abs().idxmax()})": crowd <= 0.15,
        f"4c net on the liquid half > 0 ({liquid:+.3f})": liquid > 0}
    print("\nREGISTERED RULES")
    for k, ok in rules.items():
        print("  pass " if ok else "  FAIL ", k)
    print("STEP 1:", "PASSES (ask the owner before the exam)" if all(rules.values()) else "FAILS")
    n = net["ENS"].loc[both]
    print("\nENS by quarter (%)", (n.groupby(n.index.to_period("Q")).sum() * 100).round(1).to_dict())


if __name__ == "__main__":
    main()
