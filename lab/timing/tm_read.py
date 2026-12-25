"""TIMING-L reading. ``tm_read.py ROOT dev`` prints the 36 variants on DEV only and names the one the registered rule
picks. ``tm_read.py ROOT judged ARM H Q`` reads that one configuration on JUDGED by the accept rule."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tm_book as B
import tm_data as D

DEV, JUDGED = ("2022-01-01", "2023-12-31 23:00"), ("2024-01-01", "2026-06-30 23:00")
QS = (0.1, 0.2, 0.3)


def forecasts(root: Path) -> dict[str, pd.DataFrame]:
    fc = {a: pd.read_parquet(root / f"fc_{a}.parquet") for a in ("ridge", "lgb", "set")}
    unit = {a: f / f.shift(1).rolling(B.YEAR, min_periods=180).std() for a, f in fc.items()}
    fc["ens"] = sum(unit.values()) / len(unit)
    return fc


def cut(x, span: tuple[str, str]):
    return x.loc[span[0] : span[1]]


def references(d: dict, h: int, q: float) -> dict[str, pd.Series]:
    lr = np.log1p(d["mkt"])
    level = lr.shift(1).cumsum()  # row T: the basket up to px[T]
    full = pd.Series(1.0, level.index)
    trend = (level > level.rolling(180, min_periods=120).mean()).astype(float)
    return {"always long": full, "REV24": B.exposure(B.signal(-(level - level.shift(6)), q), h), "TREND": trend}


def ic(f: pd.Series, d: dict, h: int, span: tuple[str, str]) -> float:
    return float(cut(f, span).corr(cut(d["y"][h], span)))


def dev(root: Path, d: dict) -> None:
    rows = []
    for a, f in forecasts(root).items():
        for h in D.HORIZONS:
            for q in QS:
                acc = cut(B.account(B.exposure(B.signal(f[str(h)], q), h), d), DEV)
                s = B.stats(acc)
                rows.append(
                    {
                        "arm": a,
                        "h": h,
                        "q": q,
                        "ic": ic(f[str(h)], d, h, DEV),
                        "gross_%": B.days(acc["gross"]).mean() * 100,
                        **{k: s[k] for k in ("day_%", "sharpe", "cagr_%", "maxdd_%", "q_pos", "expo")},
                    }
                )
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    mean = t.groupby(["arm", "h"])["sharpe"].mean().sort_values(ascending=False)
    print("\nnet Sharpe, mean over q:\n" + mean.round(2).to_string())
    a, h = mean.index[0]
    best = t[(t.arm == a) & (t.h == h)].sort_values("sharpe").iloc[-1]
    print(f"\nPICK by the registered rule: {a} H={h} q={best.q}")
    for name, e in references(d, h, best.q).items():
        s = B.stats(cut(B.account(e, d), DEV))
        print(
            f"DEV reference {name:12s} Sharpe {s['sharpe']:+.2f}  day {s['day_%']:+.3f} %  maxDD {s['maxdd_%']:.0f} %  exposure {s['expo']:.2f}"
        )


def show(name: str, a: pd.DataFrame) -> dict:
    s = B.stats(a)
    print(
        f"{name:26s} day {s['day_%']:+.4f} % [{s['lo']:+.4f}, {s['hi']:+.4f}] Sharpe {s['sharpe']:+.2f} CAGR {s['cagr_%']:+.1f} % maxDD "
        f"{s['maxdd_%']:.1f} % quarters {s['q_pos']}/{s['quarters']} trim {s['trim_%']:+.4f} expo {s['expo']:.2f} fee {s['fee_%']:+.4f} "
        f"funding {s['fund_%']:+.4f}"
    )
    return s


def judged(root: Path, d: dict, arm: str, h: int, q: float) -> None:
    f = forecasts(root)[arm][str(h)]
    e = B.exposure(B.signal(f, q) * B.size(d), h)
    show(f"{arm} H={h} q={q}, not sized", cut(B.account(B.exposure(B.signal(f, q), h), d), JUDGED))
    s = show(f"{arm} H={h} q={q}, sized", cut(B.account(e, d), JUDGED))
    worse = show("  at 0.15 % a side", cut(B.account(e, d, 0.0015), JUDGED))
    late = show("  one bar late", cut(B.account(e, d, late=1), JUDGED))
    ref = {k: show(k, cut(B.account(r, d), JUDGED)) for k, r in references(d, h, q).items()}
    btc = pd.DataFrame(
        {"gross": d["btc"], "fund": -d["btc_fund"], "fee": 0.0, "net": d["btc"] - d["btc_fund"], "expo": 1.0}
    )
    ref["BTC held"] = show("BTC held", cut(btc, JUDGED))
    print(
        "IC",
        round(ic(f, d, h, JUDGED), 4),
        "| by year",
        {y: round(ic(f, d, h, (str(y), str(y))), 3) for y in (2024, 2025, 2026)},
    )
    p = B.shifted(cut(e, JUDGED), d)
    print(
        f"time-shifted copies: Sharpe mean {p.mean():+.2f}, p95 {np.quantile(p, 0.95):+.2f}; beaten {np.mean(s['sharpe'] > p) * 100:.0f} %"
    )
    t = B.trades(cut(e, JUDGED), d)
    print(
        f"trades {len(t)}, win rate {np.mean(t > 0) * 100:.0f} %, mean {t.mean() * 100:+.2f} %, mean win {t[t > 0].mean() * 100:+.2f} %, "
        f"mean loss {t[t <= 0].mean() * 100:+.2f} %"
    )
    x = B.days(cut(B.account(e, d), JUDGED)["net"])
    print("by quarter, %:", (x.groupby(x.index.to_period("Q")).sum() * 100).round(1).to_dict())
    rules = {
        "1 day mean and CI90 above 0": s["day_%"] > 0 and s["lo"] > 0,
        "2 above shifted p95": s["sharpe"] > np.quantile(p, 0.95),
        "3 Sharpe above every reference": all(s["sharpe"] > r["sharpe"] for r in ref.values()),
        "4 at least 6 of 10 quarters": s["q_pos"] >= 6,
        "5 at 0.15 % and one bar late": worse["day_%"] > 0 and late["day_%"] > 0,
        "6 without best and worst 5 %": s["trim_%"] > 0,
    }
    for k, v in rules.items():
        print("PASS" if v else "FAIL", k)
    print("VERDICT:", "PASS" if all(rules.values()) else "FAIL")


if __name__ == "__main__":
    where = Path(sys.argv[1])
    with open(where / "timing.pkl", "rb") as fh:
        data = pickle.load(fh)
    if sys.argv[2] == "dev":
        dev(where, data)
    else:
        judged(where, data, sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))
