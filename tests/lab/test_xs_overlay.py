"""TRENDLS: the overlay is centred on 0.5, bounded, and empty before the first quarter."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "lab" / "xs"))
import xs_overlay as O  # noqa: E402


def test_overlay_is_centred_bounded_and_starts_with_the_first_quarter():
    days = pd.date_range("2022-06-29", periods=5)
    held = pd.DataFrame(0.25, days, list("abcd"))
    w = O.overlay(pd.Series([0.0, 0.0, 0.5, 1.0, 0.0], days), held).sum(axis=1)
    assert np.allclose(w, [0, 0, 0, 0.1, -0.1])


def test_rise_is_zero_for_the_same_book_and_positive_for_a_better_one():
    x = np.random.default_rng(0).normal(0.05, 1, 600)
    assert O.rise_ci(x, x) == (0.0, 0.0)
    assert O.rise_ci(x + 0.2, x)[0] > 0
