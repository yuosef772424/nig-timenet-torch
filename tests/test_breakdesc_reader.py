"""Causal rolling helpers of the BREAKDESC reader."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/audit/2026-12-06-mx-real-4h/readers"))
from breakdesc import day_vars, separates, window  # noqa: E402


def _daily(seed=0, n=80):
    idx = pd.date_range("2024-01-01", periods=n)
    r = np.random.default_rng(seed).normal(0, 0.02, (n, 5))
    return pd.DataFrame(r, index=idx, columns=["BTCUSDT", "A", "B", "C", "D"])


def test_no_look_ahead():
    df = _daily()
    d = df.index[50]
    base = day_vars(df, "BTCUSDT", d)
    df2 = df.copy()
    df2.loc[df2.index >= d] += 5.0                   # the day itself and the future change
    assert day_vars(df2, "BTCUSDT", d) == base
    assert window(df.index, d).max() == d - pd.Timedelta(days=1) and len(window(df.index, d)) == 30


def test_known_correlation():
    df = _daily()
    for c in df.columns[1:]:
        df[c] = df["BTCUSDT"] * 2                    # identical up to scale: all correlations 1, DISP > 0
    v = day_vars(df, "BTCUSDT", df.index[60])
    assert abs(v["CORR"] - 1) < 1e-9 and v["DISP"] > 0
    assert abs(v["BTCRET"] - df["BTCUSDT"].iloc[30:60].sum()) < 1e-12


def test_separates():
    good = np.linspace(0, 1, 101)
    assert separates(good, 2.0, 1.5)[0] and not separates(good, 2.0, 0.2)[0] and not separates(good, 0.5, 0.6)[0]
