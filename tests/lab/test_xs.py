"""lab/xs: nothing the signal or the weights use comes after the decision, and the book's money is counted right."""
import sys

import numpy as np
import pandas as pd
import pytest

from tests.scan import ROOT

sys.path.insert(0, str(ROOT / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_read  # noqa: E402
import xs_run as R  # noqa: E402


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    days, coins = pd.date_range("2023-01-01", periods=260, freq="D"), [f"C{i}" for i in range(50)]
    r = rng.normal(0, 0.02, (260, 1)) + rng.normal(0, 0.03, (260, 50))
    c = pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), days, coins)
    o, up = c.shift().fillna(100.0), 1 + rng.uniform(0, 0.02, (260, 50))
    qv = pd.DataFrame(rng.lognormal(17, 0.5, (260, 50)), days, coins)
    m = {"o": o, "h": np.maximum(o, c) * up, "l": np.minimum(o, c) / up, "c": c, "qv": qv, "vwap": (o + c) / 2,
         "px": c * (1 + rng.normal(0, 0.003, (260, 50))), "fund": pd.DataFrame(1e-4, days, coins)}
    return m


def test_features_universe_and_weights_do_not_see_the_future(market):
    cut = market["c"].index[200]
    later = {k: v.copy() for k, v in market.items()}
    for v in later.values():
        v.loc[v.index > cut] *= 1.37
    later["px"].loc[cut:] *= 0.5                                   # the price of the trade itself is not known either
    a, b = X.alpha158(market), X.alpha158(later)
    assert len(a) == 158
    for name in a:
        pd.testing.assert_frame_equal(a[name].loc[:cut], b[name].loc[:cut], obj=name)
    ua, ub = X.universe(market), X.universe(later)
    assert ua.loc[:cut].equals(ub.loc[:cut]) and ua.loc[cut].any()
    wa, wb = (B.weights(f["ROC5"], m, u) for f, m, u in ((a, market, ua), (b, later, ub)))
    pd.testing.assert_frame_equal(wa.loc[:cut], wb.loc[:cut])


def test_the_book_is_beta_neutral_and_inside_its_limits(market):
    uni = X.universe(market)
    w = B.weights(market["c"].pct_change(5), market, uni, hold=1)
    r = np.log(market["c"]).diff()
    basket = r.where(uni).mean(axis=1)
    beta = r.rolling(60, min_periods=40).cov(basket).div(basket.rolling(60, min_periods=40).var(), axis=0)
    last = w.iloc[150:]
    assert (last.abs().sum(axis=1) > 0.4).all() and (last.abs().sum(axis=1) <= 1 + 1e-9).all()
    assert last.abs().max().max() <= B.CAP + 1e-9
    assert (last * beta.loc[last.index]).sum(axis=1).abs().max() < 1e-9


def test_the_money_of_one_position_is_counted_by_hand():
    days = pd.date_range("2024-01-01", periods=4, freq="D")
    m = {"px": pd.DataFrame({"A": [100.0, 110.0, 99.0, 99.0]}, days),
         "fund": pd.DataFrame({"A": [0, 0.01, 0, 0.0]}, days)}
    p = B.pnl(pd.DataFrame({"A": [0.0, -0.5, 0.0, 0.0]}, days), m, cost=0.001)
    assert p["net"].tolist() == pytest.approx([0.0, 0.05 + 0.005 - 0.0005, -0.0005])   # a short is paid the funding


def test_the_label_starts_at_the_traded_price_not_at_the_decision_price(market):
    uni = X.universe(market)
    y = X.label(market, uni)
    d, coin = market["c"].index[150], uni.columns[uni.iloc[150]][0]
    px = market["px"][coin]
    assert y.loc[d, coin] == pytest.approx(px.iloc[155] / px.iloc[150] - 1)


def test_robust_z_is_fitted_on_the_training_rows_only():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 2, (70, 9, 4)).astype(np.float32)
    x[3, 2, 1] = np.nan
    rows = np.arange(70) < 50
    z = R.robust_z(x, rows)
    fit = x[rows][::7].reshape(-1, 4)
    med = np.nanmedian(fit, axis=0)
    want = np.clip((x - med) / (np.nanmedian(np.abs(fit - med), axis=0) * 1.4826), -3, 3)
    assert z.dtype == np.float32 and z[3, 2, 1] == 0
    np.testing.assert_allclose(z, np.nan_to_num(want), atol=1e-5)
    later = x.copy()
    later[50:] *= 9
    np.testing.assert_array_equal(R.robust_z(later, rows)[:50], z[:50])


def test_gpu_arms_are_put_back_on_their_own_days(tmp_path):
    days = pd.date_range("2024-06-01", "2026-06-30", freq="D")
    full = np.arange(len(days) * 2.0).reshape(-1, 2)
    for seed, quarters in ((0, 8), (1, 7)):                        # seed 1 is not finished
        (tmp_path / f"master_s{seed}").mkdir()
        for q in pd.period_range("2024Q3", "2026Q2", freq="Q")[:quarters]:
            np.save(tmp_path / f"master_s{seed}" / f"{q}.npy", full[days.to_period("Q") == q])
    np.savez(tmp_path / "KZ.npz", pct=full, z=-full)
    arms = xs_read.gpu_arms(tmp_path, days, pd.Index(["A", "B"]))
    assert set(arms) == {"KZ", "KZ_published", "MASTER_S0"}
    got = arms["MASTER_S0"]
    assert got.loc[:"2024-06-30"].isna().all().all()
    np.testing.assert_array_equal(got.loc["2024-07-01":], full[30:])


def test_master_shuffle_keeps_each_days_labels_and_moves_them_between_coins():
    import torch
    import xs_master as M
    lab = torch.arange(60, dtype=torch.float32).reshape(3, 20)
    lab[1, 4] = float("nan")
    u = np.ones((3, 20), bool)
    u[2, :5] = False
    out = M.shuffled(lab, u, 0)
    assert all(sorted(out[d][~out[d].isnan()].tolist()) == sorted(lab[d][~lab[d].isnan()].tolist()) for d in range(3))
    assert bool(out[1, 4].isnan()) and torch.equal(out[2, :5], lab[2, :5]) and not torch.equal(out[0], lab[0])


def test_the_ensemble_is_not_read_before_every_seed_is_complete(tmp_path):
    import xs_ens as E
    days = pd.date_range("2022-07-01", "2026-06-30", freq="D")
    uni = pd.DataFrame(True, days, list("abc"))
    q = days.to_period("Q")
    for folder, first in (("early", True), ("judged", False)):
        for s in E.SEEDS:
            d = tmp_path / folder / f"master_s{s}"
            d.mkdir(parents=True)
            for k in q.unique():
                if (k < pd.Period("2024Q3", "Q")) == first:
                    np.save(d / f"{k}.npy", np.tile([1.0, 3.0, 2.0], ((q == k).sum(), 1)))
    ranks = E.seeds(tmp_path, uni)
    assert len(ranks) == 4 and np.allclose(E.mean_rank(ranks), np.tile([1 / 3, 1.0, 2 / 3], (len(days), 1)))
    (tmp_path / "judged" / "master_s5" / "2026Q2.npy").unlink()
    with pytest.raises(SystemExit, match="judged"):
        E.seeds(tmp_path, uni)


def test_the_exam_scales_as_the_training_did_and_judges_by_the_amendment():
    pytest.importorskip("torch")
    import xs_exam as Q
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 6, 3)).astype(np.float32)
    x[5, 2, 1] = np.nan
    train, days = np.arange(60) < 40, np.arange(45, 60)
    everyone = np.ones(6, bool)
    assert np.allclose(Q.scale(x, train, everyone, days), R.robust_z(x, train)[45:], atol=1e-5)
    shifted = x.copy()
    shifted[:, 5] += 50                                            # a sealed coin must not move the scaling
    free = np.arange(6) < 5
    assert np.allclose(Q.scale(shifted, train, free, days)[:, :5], Q.scale(x, train, free, days)[:, :5])
    good, thin, bad = {"net": 0.03, "lo": 0.01}, {"net": 0.03, "lo": -0.01}, {"net": -0.01, "lo": -0.04}
    assert [Q.verdict(*v) for v in ((good, good), (good, bad), (thin, good), (bad, good))] == [
        "PASS", "UNDECIDED", "UNDECIDED", "FAIL"]


def test_the_paper_book_never_rewrites_a_day_and_pays_its_entry():
    pytest.importorskip("torch")
    import xs_paper as P
    days = pd.date_range("2026-12-30", periods=5, freq="D")
    old = pd.DataFrame({"day": days[:2], "book": "all", "coin": "A", "w": [0.5, 0.5]})
    new = pd.DataFrame({"day": days[:4], "book": "all", "coin": "A", "w": [0.1, 0.1, 0.4, 0.4]})
    pos = P.add_days(old, new)
    assert pos["w"].tolist() == [0.5, 0.5, 0.4, 0.4]
    index = pd.date_range("2026-12-20", days[3], freq="D")
    m = {"px": pd.DataFrame({"A": 100 * 1.01 ** np.arange(len(index))}, index),
         "fund": pd.DataFrame({"A": 0.0}, index)}
    r = P.results(pos, m, pd.Period("2026-12", "M"))
    assert r["day"].tolist() == list(days[:3])                     # the last day has no exit price yet
    assert np.allclose(r["net"], [0.5 * 0.01 - 0.5 * B.COST, 0.005, 0.004 - 0.1 * B.COST])
    assert r["final"].tolist() == [True, False, False]             # the last funding of 12-31 is paid in January


def test_the_frozen_paper_model_is_the_registered_one():
    import hashlib
    raw = (ROOT / "lab/xs/frozen_masterens/weights.npz").read_bytes()
    text = (ROOT / "docs/audit/2026-12-23-master-paper/PREREGISTERED.md").read_text(encoding="utf-8")
    assert hashlib.sha256(raw).hexdigest() in text


def test_held_out_coins_are_split_evenly_and_scored_by_the_model_that_never_saw_them():
    pytest.importorskip("torch")
    import xs_hold as H
    from xs_master import fold_of
    coins = pd.Index([f"C{i:03d}" for i in range(747)])
    fold = fold_of(coins)
    assert sorted(np.bincount(fold)) == [149, 149, 149, 150, 150]
    mixed = coins[np.random.default_rng(0).permutation(747)]       # a coin keeps its fold in any column order
    assert dict(zip(mixed, fold_of(mixed), strict=True)) == dict(zip(coins, fold, strict=True))
    index = pd.date_range("2026-01-01", periods=2)
    ranks = [pd.DataFrame(float(k), index, coins) for k in range(5)]   # model k says k
    assert (H.crossed(ranks, fold, 0).to_numpy() == fold).all()
    assert (H.crossed(ranks, fold, 2).to_numpy() == (fold + 2) % 5).all()
    good, flat = {"net": 0.05, "lo": 0.02}, {"net": 0.01, "lo": -0.02}
    assert H.verdict(good, (0.0, -0.01, 0.01), 0.05) == "UNSEEN COINS PAY"
    assert H.verdict(flat, (0.04, 0.02, 0.06), 0.05) == "SEEN COINS PAY MORE"
    assert H.verdict(flat, (0.02, -0.01, 0.05), 0.03) == "UNDECIDED"


def test_the_scaling_of_held_out_coins_comes_from_the_others():
    x = np.random.default_rng(0).normal(size=(60, 6, 3)).astype(np.float32)
    rows, coins = np.arange(60) < 40, np.arange(6) < 5
    other = x.copy()
    other[:, 5] += 50
    assert np.array_equal(R.robust_z(x, rows, coins)[:, :5], R.robust_z(other, rows, coins)[:, :5])
    assert np.array_equal(R.robust_z(x, rows, np.ones(6, bool)), R.robust_z(x, rows))


def test_the_market_columns_do_not_see_a_held_out_coin():
    pytest.importorskip("torch")
    import xs_master as M
    rng, index = np.random.default_rng(0), pd.date_range("2026-01-01", periods=80)
    coins = ["BTCUSDT", "ETHUSDT", "A", "B"]
    m = {k: pd.DataFrame(np.exp(rng.normal(size=(80, 4)) / 10), index, coins) for k in ("c", "qv")}
    uni, seen = pd.DataFrame(True, index, coins), np.array([False, True, True, False])
    other = {k: v.assign(B=v["B"] * np.arange(1, 81)) for k, v in m.items()}
    assert np.array_equal(M.market(m, uni & seen), M.market(other, uni & seen), equal_nan=True)
    assert np.array_equal(M.market(m, uni & np.ones(4, bool)), M.market(m, uni), equal_nan=True)
