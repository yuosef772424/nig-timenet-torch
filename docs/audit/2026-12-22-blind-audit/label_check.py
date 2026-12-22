"""The lead's own check of the blind audit's finding 2, on other candles (4 h, 23 coins): how much of
the "relative" label is the market? Usage: label_check.py ROOT   (ROOT/raw4h/<COIN>.parquet of lab/xs/xs_fetch.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-08-external-features"))
from fetch_vision import COINS23  # noqa: E402

BARS = 5


def close(root: Path, coin: str) -> pd.Series:
    d = pd.read_parquet(root / "raw4h" / f"{coin}.parquet")
    return pd.Series(d["c"].to_numpy(), pd.to_datetime(d["t"].astype("int64"), unit="ms"))


def main(root: Path) -> None:
    lc = np.log(pd.DataFrame({c: close(root, c) for c in COINS23}).loc["2023":"2026-06-23"])
    vol = lc.diff().rolling(60).std()
    move, w = (lc.shift(-BARS) - lc).where(vol.notna()), 1 / vol
    market = move.mean(axis=1)
    exposure = w.sub(w.mean(axis=1), axis=0).mul(market, axis=0)     # known weight x the market's move
    scaled = move * w
    labels = {"demean, then scale (the code)": move.sub(market, axis=0) * w,
              "scale, then demean": scaled.sub(scaled.mean(axis=1), axis=0)}
    for name, lab in labels.items():
        ok = (lab.notna() & exposure.notna()).to_numpy()
        share = np.corrcoef(lab.to_numpy()[ok], exposure.to_numpy()[ok])[0, 1] ** 2
        ic = (-vol).where(lab.notna()).rank(axis=1).corrwith(lab.rank(axis=1), axis=1)
        print(f"{name:30s} share of variance {share:.3f} | IC of low volatility: market falls "
              f"{ic[market < 0].mean():+.3f}, rises {ic[market > 0].mean():+.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
