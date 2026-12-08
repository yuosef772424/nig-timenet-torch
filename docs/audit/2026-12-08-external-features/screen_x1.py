"""Round X1 (PREREGISTERED.md, 2026-12-08 20:16 UTC): screen of inputs not derived from the coin's candles.

Usage: python screen_x1.py EXT_DIR OUT_PARQUET   (EXT_DIR holds fetch_vision.py's funding_* / metrics_* files)
Prints S1 per feature and the market-wide information lines; writes the 4 h feature panel (for S2 and the arm).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = [("2023-01-05 12:00", "2023-07-04 12:00"), ("2023-07-04 12:00", "2023-12-31 12:00"),
         ("2023-12-31 12:00", "2024-06-28 12:00"), ("2024-06-28 12:00", "2024-12-25 12:00"),
         ("2024-12-25 12:00", "2025-06-23 12:00"), ("2025-06-23 12:00", "2025-12-20 12:00"),
         ("2025-12-20 12:00", "2026-06-18 12:00")]
FEATURES = ["FUND", "FUND_CHG", "OI_CHG_4H", "OI_CHG_24H", "TOP_LS", "TOP_LS_CHG_24H", "ACC_LS", "ACC_LS_CHG_24H",
            "TAKER_4H", "TAKER_24H"]
HOLD = 5   # bars of 4 h


def coin_frame(ext: Path, coin: str, grid: pd.DatetimeIndex) -> pd.DataFrame:
    m = pd.read_parquet(ext / f"metrics_{coin}.parquet")
    m["t"] = pd.to_datetime(m["create_time"])
    m = m.drop_duplicates("t").set_index("t").sort_index()
    m = m[(m["sum_open_interest"] > 0) & (m["sum_open_interest_value"] > 0)]
    px = m["sum_open_interest_value"] / m["sum_open_interest"]
    taker = np.log(m["sum_taker_long_short_vol_ratio"].where(lambda s: s > 0))
    # a value at t uses records stamped <= t: asof on the 5-minute series, rolling means over the trailing window
    asof = lambda s: s.reindex(grid, method="ffill", tolerance=pd.Timedelta("30min"))   # noqa: E731
    oi = np.log(asof(m["sum_open_interest"]))
    top = np.log(asof(m["sum_toptrader_long_short_ratio"].where(lambda s: s > 0)))
    acc = np.log(asof(m["count_long_short_ratio"].where(lambda s: s > 0)))
    f = pd.read_parquet(ext / f"funding_{coin}.parquet")
    f["t"] = pd.to_datetime(f["calc_time"], unit="ms")
    fr = f.drop_duplicates("t").set_index("t").sort_index()["last_funding_rate"]
    d = pd.DataFrame(index=grid)
    d["FUND"] = fr.reindex(grid, method="ffill")
    d["FUND_CHG"] = d["FUND"] - fr.shift(3).reindex(grid, method="ffill")
    d["OI_CHG_4H"] = oi - oi.shift(1)
    d["OI_CHG_24H"] = oi - oi.shift(6)
    d["TOP_LS"], d["TOP_LS_CHG_24H"] = top, top - top.shift(6)
    d["ACC_LS"], d["ACC_LS_CHG_24H"] = acc, acc - acc.shift(6)
    d["TAKER_4H"] = asof(taker.rolling("4h").mean())
    d["TAKER_24H"] = asof(taker.rolling("24h").mean())
    lp = np.log(asof(px))
    d["FWD"] = lp.shift(-HOLD) - lp
    d["coin"] = coin
    return d


def ic_series(panel: pd.DataFrame, feat: str, target: str = "REL") -> pd.Series:
    """Spearman IC per timestamp (Pearson of within-timestamp ranks), timestamps with >= 15 coins valued."""
    g = panel[[feat, target]].dropna()
    lvl = g.index.get_level_values(0)
    r = g.groupby(level=0).rank()
    r = r - r.groupby(lvl).transform("mean")
    num = (r[feat] * r[target]).groupby(lvl).sum()
    den = np.sqrt((r[feat] ** 2).groupby(lvl).sum() * (r[target] ** 2).groupby(lvl).sum())
    n = g.groupby(level=0).size()
    return (num / den)[n >= 15].replace([np.inf, -np.inf], np.nan).dropna()


def fold_means(s: pd.Series) -> list[float]:
    return [s[(s.index >= a) & (s.index < b)].mean() for a, b in FOLDS]


def verdict(fm: list[float]) -> str:
    fm = np.array(fm)
    mean, sd = fm.mean(), fm.std(ddof=1)
    t = mean / (sd / np.sqrt(len(fm))) if sd > 0 else np.nan
    same = int((np.sign(fm) == np.sign(mean)).sum())
    ok = same >= 5 and abs(mean) >= 0.015 and abs(t) >= 2
    per = " ".join(f"{x:+.3f}" for x in fm)
    return f"pooled {mean:+.4f} t {t:+.2f} same sign {same}/7 | per fold {per} | S1 {'PASS' if ok else 'fail'}"


def main(ext: Path, out: Path) -> None:
    coins = sorted(p.name.removeprefix("metrics_").removesuffix(".parquet") for p in ext.glob("metrics_*.parquet"))
    grid = pd.date_range("2022-01-01", "2026-06-30", freq="4h")
    panel = pd.concat([coin_frame(ext, c, grid) for c in coins]).rename_axis("t").set_index("coin", append=True)
    panel["REL"] = panel["FWD"] - panel.groupby(level=0)["FWD"].transform("mean")
    panel.to_parquet(out)
    print(f"coins {len(coins)}; rows {len(panel)}; valued REL {panel['REL'].notna().sum()}")
    print("== S1: cross-sectional rank IC with the next 5-bar relative return (fold TEST windows)")
    for feat in FEATURES:
        s = ic_series(panel, feat)
        pre = s[s.index < FOLDS[0][0]].mean()
        print(f"  {feat:15s} {verdict(fold_means(s))} | 2022 {pre:+.3f}")
    print("== information: market-wide means against the basket's next 5-bar return (time-series IC per fold)")
    mk = panel.groupby(level=0).agg(FUND=("FUND", "mean"), OI_CHG_24H=("OI_CHG_24H", "mean"),
                                    TAKER_24H=("TAKER_24H", "mean"), BASKET=("FWD", "mean"))
    for feat in ("FUND", "OI_CHG_24H", "TAKER_24H"):
        fm = [mk.loc[(mk.index >= a) & (mk.index < b), [feat, "BASKET"]].dropna().corr(method="spearman").iloc[0, 1]
              for a, b in FOLDS]
        print(f"  market {feat:11s} per fold " + " ".join(f"{x:+.3f}" for x in fm))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
