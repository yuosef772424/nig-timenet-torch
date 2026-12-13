"""Pure helpers of the AGEDECAY reader: month bucketing and the fixed-effects slope."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/audit/2026-12-06-mx-real-4h/readers"))
from agedecay import boot_slope, fe_slope, month_of  # noqa: E402


def test_month_of():
    s = pd.Timestamp("2023-01-11")
    t = [s, s + pd.Timedelta(days=29.9), s + pd.Timedelta(days=30), s + pd.Timedelta(days=400)]
    assert list(month_of(t, s)) == [1, 1, 2, 6]
    assert list(month_of(t, s, clip=None)) == [1, 1, 2, 14]


def test_fe_slope_ignores_fold_level():
    m = np.tile(np.arange(1, 7), 7)
    fold = np.repeat(np.arange(7), 6)
    ic = -0.01 * m + fold * 0.3                    # fold levels differ, common slope -0.01
    assert abs(fe_slope(ic, m, fold) + 0.01) < 1e-12
    lo, hi = boot_slope(ic, m, fold, n=50)
    assert abs(lo + 0.01) < 1e-9 and abs(hi + 0.01) < 1e-9
