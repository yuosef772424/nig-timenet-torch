"""Pure helpers of the ALPHAATTR reader."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/audit/2026-12-06-mx-real-4h/readers"))
from alphaattr import mom_decile, tercile, tercile_edges, top_share, verdict  # noqa: E402


def test_deciles_fitted_per_timestamp():
    ts = np.repeat([0, 1], 10)
    r = np.concatenate([np.arange(10.0), np.arange(10.0) * 100 - 7])
    assert list(mom_decile(r, ts)) == list(range(10)) * 2


def test_terciles():
    e = tercile_edges(np.arange(9.0))
    assert list(tercile(np.array([0.0, 4.0, 8.0]), e)) == [0, 1, 2]


def test_top_share_and_verdict():
    good = pd.Series({"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0, "f": 0.5, "g": 0.5})
    fresh = pd.Series({"a": -3.0, "b": -3.0, "c": -2.0, "f": -1.0, "g": -1.0})
    top, sg, sl, tot = top_share(good, fresh)
    assert top == ["a", "b", "c", "d", "e"]
    assert abs(sg - 15 / 16) < 1e-12 and abs(sl - 8 / 10) < 1e-12 and tot == -10.0
    assert verdict(sg, sl, tot)[0] == "CONCENTRATED"
    assert verdict(sg, 0.5, tot)[0] == "DIFFUSE"
    assert verdict(0.5, sl, tot)[0] == "DIFFUSE"
    v, note = verdict(sg, sl, 2.0)
    assert v == "DIFFUSE" and "not applicable" in note
