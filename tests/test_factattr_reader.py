"""Pure helpers of the FACTATTR / EDGEDECAY reader."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/audit/2026-12-06-mx-real-4h/readers"))
from factattr import decompose, ols_nw, roll_share  # noqa: E402


def test_ols_and_decomposition():
    rng = np.random.default_rng(0)
    mom, act = rng.normal(0, 1, 4000), rng.normal(0, 1, 4000)
    y = 0.5 * mom + 0.02 * rng.normal(size=4000) + 0.01 * rng.normal(size=4000)
    x = np.column_stack([mom + 0.3, act])
    b, t, r2 = ols_nw(y, x)
    assert abs(b[1] - 0.5) < 0.03 and abs(b[2]) < 0.03 and abs(b[0] + 0.15) < 0.05 and r2 > 0.9
    dec = decompose(y, x, b)
    assert abs(dec["mean"] - (dec["alpha"] + dec["parts"].sum())) < 1e-12
    assert abs(dec["alpha"] - b[0]) < 1e-9


def test_nw_matches_statsmodels_when_available():
    sm = __import__("pytest").importorskip("statsmodels.api")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = x @ [0.3, -0.2] + rng.normal(size=500)
    _, t, _ = ols_nw(y, x)
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 5}).tvalues
    assert np.allclose(t, ref, rtol=1e-6)


def test_roll_share():
    x = np.arange(10.0)
    p5, share, n = roll_share(x, 3, 1.0)      # windows 1..8 (means); <= 1.0 is one window
    assert n == 8 and abs(share - 1 / 8) < 1e-12 and p5 < 2
