"""N9BESIDE: the exposure of a day knows nothing after its midnight and is the mean of the last 72 hours."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "lab" / "n9"))
import beside as N  # noqa: E402


def test_exposure_is_the_mean_of_three_days_and_sees_no_later_bar():
    bars = pd.date_range("2023-01-01", periods=60, freq="4h")
    raw = pd.Series(np.random.default_rng(0).random(60), bars)
    days = pd.date_range("2022-12-30", periods=12)
    e = N.exposure(raw, days)
    d = pd.Timestamp("2023-01-06")
    assert np.isclose(e[d], raw.loc[d - pd.Timedelta("68h"):d].mean()) and e[pd.Timestamp("2023-01-02")] == 0
    later = raw.copy()
    later[later.index > d] = 9.0
    assert np.isclose(N.exposure(later, days)[d], e[d])
