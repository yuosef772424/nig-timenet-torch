"""lab/direct/conf158.py: the sure and the unsure half share the best and the worst fifth."""
import sys

import numpy as np
import pandas as pd

from tests.scan import ROOT

sys.path[:0] = [str(ROOT / "lab" / "xs"), str(ROOT / "lab" / "direct")]
import conf158 as C  # noqa: E402


def test_the_halves_split_the_ends_by_sureness_and_nothing_else():
    s = pd.DataFrame([np.arange(50, dtype=float)])
    m = pd.DataFrame([np.where(np.arange(50) % 2 == 0, 1.0, 0.0)])
    a, b = (np.asarray(k)[0] for k in C.halves(s, m))
    assert np.flatnonzero(a == 1).tolist() == [40, 42, 44, 46, 48]
    assert np.flatnonzero(b == 1).tolist() == [41, 43, 45, 47, 49]
    assert np.flatnonzero(a == -1).tolist() == [0, 2, 4, 6, 8] and np.flatnonzero(b == -1).tolist() == [1, 3, 5, 7, 9]
    m.iloc[0, 45] = np.nan
    assert np.isnan(np.asarray(C.halves(s, m)[0])[0, 45])
