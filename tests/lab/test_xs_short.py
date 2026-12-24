"""The second paper book: the filter touches only the shorts and sees nothing of the future; its model is the registered
one."""
import hashlib
import sys

import numpy as np
import pandas as pd
import pytest

from tests.scan import ROOT

sys.path.insert(0, str(ROOT / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_short as Z  # noqa: E402


@pytest.fixture(scope="module")
def market():
    rng, n, k = np.random.default_rng(3), 260, 60
    days, coins = pd.date_range("2024-01-01", periods=n, freq="D"), [f"C{i}" for i in range(k)]
    c = pd.DataFrame(100 * np.exp((rng.normal(0, 0.02, (n, 1)) + rng.normal(0, 0.05, (n, k))).cumsum(0)), days, coins)
    m = {"c": c, "px": c * (1 + rng.normal(0, 0.003, (n, k))),
         "qv": pd.DataFrame(rng.lognormal(17, 0.5, (n, k)), days, coins),
         "fund": pd.DataFrame(rng.normal(0, 1e-4, (n, k)), days, coins)}
    return m, c.notna(), pd.DataFrame(rng.random((n, k)), days, coins), rng.random((n, k))


def test_the_filter_drops_the_riskiest_shorts_and_keeps_the_gross_and_the_longs(market):
    m, uni, sig, risk = market
    b = Z.books(sig, m, uni, risk)
    raw, day = b["raw"], 200
    cut, out = Z.filtered(raw, risk)
    pd.testing.assert_frame_equal(b["base"], B.weights(sig, m, uni))   # the unfiltered book is the first paper book's
    pd.testing.assert_frame_equal(cut.clip(lower=0), raw.clip(lower=0))
    assert np.allclose(cut.clip(upper=0).sum(axis=1), raw.clip(upper=0).sum(axis=1))
    short = raw.iloc[day].to_numpy() < 0
    # a fifth of 6 is rounded up, as in the reading
    assert short.sum() == 6 and out[day].sum() == 2 and not out[day][~short].any()
    assert risk[day][out[day]].min() > risk[day][short & ~out[day]].max()
    assert (cut.iloc[day].to_numpy()[out[day]] == 0).all()
    assert (cut.iloc[0] == 0).all()                                # a day without a book stays empty, not NaN


def test_the_risk_features_do_not_see_the_future_and_do_not_need_the_far_past(market):
    m, uni, _, _ = market
    free, cut = np.ones(uni.shape[1], bool), 240
    names, a = Z.features(m, uni, free)
    later = {k: v.copy() for k, v in m.items()}
    for v in later.values():
        v.iloc[cut + 1:] *= 1.5
    later["px"].iloc[cut:] *= 0.5
    later["fund"].iloc[cut - 1:] *= 9                              # the funding row before the decision is not over yet
    np.testing.assert_array_equal(a[:cut + 1], Z.features(later, uni, free)[1][:cut + 1])
    late = {k: v.iloc[30:] for k, v in m.items()}                  # the paper ROOT starts 210 days before the first day
    np.testing.assert_allclose(a[cut:], Z.features(late, uni.iloc[30:], free)[1][cut - 30:], rtol=1e-4, atol=1e-6)
    assert len(names) == a.shape[2] == 13


def test_the_ledger_keeps_a_recorded_day(tmp_path):
    pytest.importorskip("torch")
    f, days = tmp_path / "positions.csv", pd.date_range("2026-12-25", periods=2)
    new = pd.DataFrame({"day": days, "book": "all_base", "coin": "A", "w": [0.1, 0.2]})
    Z.record(f, new.iloc[:1], ["day", "book", "coin"])
    assert Z.record(f, new.assign(w=0.9), ["day", "book", "coin"])["w"].tolist() == [0.1, 0.9]


def test_the_frozen_risk_model_is_the_registered_one():
    text = (ROOT / "docs/audit/2026-12-24-shortrisk-paper/PREREGISTERED.md").read_text(encoding="utf-8")
    assert hashlib.sha256(Z.MODEL.read_bytes()).hexdigest() in text
    names = next(ln for ln in Z.MODEL.read_text().splitlines() if ln.startswith("feature_names="))
    assert len(names.split("=")[1].split()) == 13
