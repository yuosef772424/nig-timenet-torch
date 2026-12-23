"""Rule C1 (docs/RULES.md): every metric states what a TRIVIAL model scores on it, and the number is tested here.

One ``test_trivial_baseline_<metric>`` per name in ``stats.metrics.__all__`` (the coverage test below fails when a
metric is added without one). "Trivial" = a constant score, the best constant, a shuffled score, or an in-bar
position style predictor that knows nothing about the target. A metric whose trivial baseline already scores
"perfectly" is not evidence on its own (see ece: a constant at the base rate scores 0).
"""

import numpy as np
import pytest

from nig_timenet_torch.stats import metrics

N = 4000
NAN = float("nan")


@pytest.fixture
def rng():
    """A fresh generator per test, so a test's numbers do not depend on which tests ran before it."""
    return np.random.default_rng(20261102)


def test_every_metric_has_a_trivial_baseline_test():
    missing = [m for m in metrics.__all__ if f"test_trivial_baseline_{m}" not in globals()]
    assert not missing, f"stats/metrics.py metrics without a trivial-baseline test (rule C1): {missing}"


def test_trivial_baseline_auc(rng):
    y = (rng.random(N) < 0.3).astype(float)
    assert metrics.auc(y, np.zeros(N)) == 0.5, "a constant score is exactly chance"
    assert metrics.auc(y, rng.random(N)) == pytest.approx(0.5, abs=0.03), "a shuffled score is chance"
    assert metrics.auc(y, y) == 1.0 and metrics.auc(y, -y) == 0.0


def test_trivial_baseline_rank_ic(rng):
    y, groups = rng.normal(size=N), np.repeat(np.arange(N // 20), 20)
    assert np.isnan(metrics.rank_ic(y, np.zeros(N), groups)), "a constant prediction has no rank IC (undefined, not 0)"
    shuffled = metrics.rank_ic(y, rng.normal(size=N), groups)
    assert abs(shuffled) < 0.03, "a shuffled prediction has rank IC ~ 0 (std of the mean over 200 groups ~ 0.016)"
    assert metrics.rank_ic(y, y, groups) == pytest.approx(1.0)


def test_trivial_baseline_pearson(rng):
    y = rng.normal(size=N)
    assert np.isnan(metrics.pearson(y, np.zeros(N)))
    assert abs(metrics.pearson(y, rng.normal(size=N))) < 0.06  # 3.8 sigma at n=4000
    assert metrics.pearson(y, y) == pytest.approx(1.0)


def test_trivial_baseline_spearman(rng):
    y = rng.normal(size=N)
    assert np.isnan(metrics.spearman(y, np.zeros(N)))
    assert abs(metrics.spearman(y, rng.normal(size=N))) < 0.06
    assert metrics.spearman(y, np.exp(y)) == pytest.approx(1.0), "monotone transform keeps the rank order"


def test_trivial_baseline_wilson_interval(rng):
    """A coin-flip classifier (success rate 1/2) has an interval that contains 0.5: not evidence of skill."""
    lo, hi = metrics.wilson_interval(N // 2, N)
    assert lo < 0.5 < hi
    assert all(np.isnan(v) for v in metrics.wilson_interval(0, 0))
    lo, hi = metrics.wilson_interval(int(0.6 * N), N)
    assert lo > 0.5, "a real 60 % hit rate at n=4000 excludes chance"


def test_trivial_baseline_pinball_loss(rng):
    """The best constant is the empirical q-quantile; any model must beat THAT, not zero."""
    y = rng.normal(size=N)
    for q in (0.1, 0.5, 0.9):
        best_constant = metrics.pinball_loss(y, np.full(N, np.quantile(y, q)), q)
        assert best_constant > 0.05
        for c in (-1.0, 0.0, 1.0, float(y.mean())):
            assert metrics.pinball_loss(y, np.full(N, c), q) >= best_constant - 1e-9
    assert metrics.pinball_loss(y, y, 0.5) == 0.0


def test_trivial_baseline_ece(rng):
    """A constant at the base rate is perfectly calibrated (ECE ~ 0): ECE alone is never evidence of skill."""
    y = (rng.random(N) < 0.3).astype(float)
    assert metrics.ece(y, np.full(N, y.mean())) < 1e-9
    assert metrics.ece(y, np.full(N, 0.9)) > 0.5, "a confidently wrong constant is far from calibrated"
    assert np.isnan(metrics.ece(np.array([]), np.array([])))


def test_trivial_baseline_ece_bins(rng):
    """A constant probability lands in exactly one bin (all other bins empty -> NaN means)."""
    y = (rng.random(N) < 0.3).astype(float)
    counts, mean_y, mean_p = metrics.ece_bins(y, np.full(N, 0.35))
    assert counts.sum() == N and (counts > 0).sum() == 1
    assert np.isnan(mean_y[counts == 0]).all() and np.isnan(mean_p[counts == 0]).all()


def test_trivial_baseline_mae(rng):
    """The best constant for MAE is the median; predicting 0 or the mean scores worse (skewed y)."""
    y = rng.exponential(size=N)  # skewed: median != mean
    best = metrics.mae(y, np.full(N, np.median(y)))
    assert best > 0.1
    assert metrics.mae(y, np.full(N, y.mean())) > best
    assert metrics.mae(y, np.zeros(N)) > best
    assert metrics.mae(y, y) == 0.0


def test_trivial_baseline_average_ranks(rng):
    """Not a skill metric (a helper): a constant column has every rank equal to the mean rank (n + 1) / 2."""
    assert (metrics.average_ranks(np.zeros(7)) == 4.0).all()


def _coin_errors(rng, n_coins=8, per=400):
    """Coins with very different error scales; the true error shrinks with a hidden confidence."""
    groups = np.repeat(np.arange(n_coins), per)
    scale = np.repeat(10.0 ** np.arange(n_coins), per)
    conf = rng.random(n_coins * per)
    return groups, conf, scale * (1.5 - conf)


def test_trivial_baseline_confidence_error_spearman(rng):
    groups, conf, err = _coin_errors(rng)
    assert metrics.confidence_error_spearman(err, np.zeros(len(err)), groups) == 0.0, "constant confidence: 0"
    assert metrics.confidence_error_spearman(err, conf, groups) <= -0.8, "a real confidence passes T-conf"
    assert metrics.confidence_error_spearman(err, -conf, groups) >= 0.8, "an inverted one is caught too"
    # a shuffled confidence: rho over 10 bin means has sd ~0.33, so <= -0.8 happens by chance in well under 3 % of draws
    # (hence T-conf also demands the gap CI above 0); a coin with a huge error scale must not move that rate
    scale = np.where(groups == groups.max(), 1e6, 1.0) * rng.random(len(groups))
    null = [metrics.confidence_error_spearman(scale, rng.random(len(scale)), groups) for _ in range(100)]
    assert np.mean(np.asarray(null) <= -0.8) < 0.03 and abs(np.mean(null)) < 0.1


def test_trivial_baseline_confidence_error_gap(rng):
    groups, conf, err = _coin_errors(rng)
    assert metrics.confidence_error_gap(err, np.zeros(len(err)), groups) == (0.0, 0.0, 0.0)
    gap, lo, hi = metrics.confidence_error_gap(err, rng.random(len(err)), groups)
    assert lo <= 0.0 <= hi, "a shuffled confidence has a gap CI that contains 0"
    gap, lo, hi = metrics.confidence_error_gap(err, conf, groups)
    assert gap > 0.5 and lo > 0.0, "a real confidence has a positive gap above its CI"


def test_trivial_baseline_width_below_share(rng):
    r = rng.random(N) + 0.1
    assert metrics.width_below_share(np.zeros(N), r) == 1.0, "zero width scores perfectly: never read alone"
    assert metrics.width_below_share(r * 2, r) == 0.0
    assert np.isnan(metrics.width_below_share([], []))


def test_trivial_baseline_interval_coverage(rng):
    y = rng.normal(size=N)
    assert metrics.interval_coverage(y, np.full(N, 0.0), np.full(N, 0.0)) == 0.0, "a zero-width interval covers ~0"
    assert metrics.interval_coverage(y, np.full(N, -np.inf), np.full(N, np.inf)) == 1.0, "infinite covers all"
    z = 1.2815515655446004  # exact 80 % two-sided normal quantile
    assert metrics.interval_coverage(y, np.full(N, -z), np.full(N, z)) == pytest.approx(0.8, abs=0.02)


def test_trivial_baseline_block_bootstrap_ci(rng):
    days = np.repeat(np.arange(N // 20), 20)
    noise = rng.normal(size=N)
    mean, lo, hi = metrics.block_bootstrap_ci(noise, days)
    assert lo < 0.0 < hi, "zero-mean noise: the 95 % CI contains 0"
    assert metrics.block_bootstrap_ci(np.full(N, 0.3), days)[1:] == pytest.approx((0.3, 0.3)), "a constant has no width"
    # rows of one day move together: the iid CI (one row per block) is far too narrow for them
    daily = np.repeat(rng.normal(size=N // 20), 20) + 0.1 * rng.normal(size=N)
    wide = metrics.block_bootstrap_ci(daily, days)
    iid = metrics.block_bootstrap_ci(daily, np.arange(N))
    assert (wide[2] - wide[1]) > 2.0 * (iid[2] - iid[1]), "dependence-aware CI is wider than the iid one"
    assert np.isnan(metrics.block_bootstrap_ci(noise, np.zeros(N))[1]), "one block: no interval"
    assert metrics.block_bootstrap_ci(noise, days, level=0.999)[2] > hi, "a higher level widens the interval"
    assert np.isnan(metrics.block_bootstrap_ci(np.full(3, np.nan), np.arange(3))[0])


def test_trivial_baseline_r2(rng):
    """The best constant for R^2 is mean(y) and scores exactly 0; any other constant or a shuffled score is below 0."""
    y = rng.normal(loc=2.0, size=N)
    assert metrics.r2(y, np.full(N, y.mean())) == pytest.approx(0.0, abs=1e-12)
    assert metrics.r2(y, np.zeros(N)) < 0
    assert metrics.r2(y, rng.permutation(y)) < 0
    assert metrics.r2(y, y) == 1.0
    assert np.isnan(metrics.r2(np.ones(5), np.zeros(5))), "constant y: undefined, not 0"


def test_trivial_baseline_partial_rank_ic(rng):
    groups = np.repeat(np.arange(N // 40), 40)
    vol = rng.lognormal(size=N)
    y = vol * rng.normal(size=N) ** 2  # the truth scales with the baseline (a volatility-like target)
    assert metrics.rank_ic(y, vol, groups) > 0.3, "the baseline alone has a large rank IC"
    assert np.isnan(metrics.partial_rank_ic(y, 2 * vol + 1, vol, groups)), \
        "a prediction with the baseline's ranks has nothing beyond it (undefined, not 0)"
    assert abs(metrics.partial_rank_ic(y, vol * rng.lognormal(0, 0.1, N), vol, groups)) < 0.05, \
        "the baseline plus noise has ~0 skill net of it"
    extra = rng.normal(size=N)
    y2 = vol + extra
    assert metrics.partial_rank_ic(y2, vol + extra, vol, groups) > 0.5, "information beyond the baseline counts"
    assert np.isnan(metrics.partial_rank_ic(y, vol, vol, np.arange(N))), "groups of 1 row: undefined"


def test_trivial_baseline_rank_ic_se(rng):
    groups = np.repeat(np.arange(N // 40), 40)
    y = rng.normal(size=N)
    ic, se, n = metrics.rank_ic_se(y, rng.permutation(y), groups)
    assert n == N // 40 and se > 0 and abs(ic) < 3 * se, "a shuffled prediction is within 3 se of 0"
    p = rng.permutation(y)
    assert metrics.rank_ic_se(y, p, groups)[0] == pytest.approx(metrics.rank_ic(y, p, groups)), "the mean is rank_ic"
    assert metrics.rank_ic_se(y, y + rng.normal(size=N), groups)[0] > 10 * se, "a real signal is far outside"
    assert metrics.rank_ic_se([], [], [])[2] == 0 and np.isnan(metrics.rank_ic_se(y[:40], y[:40], groups[:40])[1])


def test_trivial_baseline_within_group_spearman(rng):
    groups = np.repeat(np.arange(N // 100), 100)
    scale = np.repeat(rng.lognormal(0, 1, N // 100), 100)
    a = scale * rng.random(N)
    assert metrics.spearman(a, scale) > 0.5, "pooled, the coin scale alone ranks the rows"
    assert abs(metrics.within_group_spearman(a, scale + 1e-9 * rng.random(N), groups)) < 0.1, \
        "within a coin the scale carries no order"
    assert np.isnan(metrics.within_group_spearman(a, np.ones(N), groups)), "a constant is undefined"
    assert metrics.within_group_spearman(a, 2 * a, groups) == pytest.approx(1.0)


def test_confidence_error_gap_day_blocks(rng):
    """B-025: the block bootstrap is wider than the iid one when the error moves together inside a block."""
    groups, conf, err = _coin_errors(rng)
    days = np.arange(len(err)) % 20                       # 20 blocks across the coins
    shock = rng.lognormal(0, 1.0, 20)[days]
    e = err * shock
    g_iid, lo_iid, hi_iid = metrics.confidence_error_gap(e, conf, groups)
    g_blk, lo_blk, hi_blk = metrics.confidence_error_gap(e, conf, groups, blocks=days)
    assert g_blk == pytest.approx(g_iid)
    assert hi_blk - lo_blk > hi_iid - lo_iid
    assert metrics.confidence_error_gap(err, np.zeros(len(err)), groups, blocks=days) == (0.0, 0.0, 0.0)
    _, lo, hi = metrics.confidence_error_gap(err, rng.random(len(err)), groups, blocks=days)
    assert lo <= 0.0 <= hi


def test_trivial_baseline_group_rank_ics(rng):
    groups = np.repeat(np.arange(N // 40), 40)
    y = rng.normal(size=N)
    p = y + rng.normal(size=N)
    keys, vals = metrics.group_rank_ics(y, rng.permutation(y), groups)
    assert len(keys) == N // 40 and abs(vals.mean()) < 0.04, "a shuffled prediction: terms centred on 0"
    keys, vals = metrics.group_rank_ics(y, p, groups)
    assert vals.mean() == pytest.approx(metrics.rank_ic(y, p, groups)), "the mean is rank_ic"
    k2, v2 = metrics.group_rank_ics(y, p, groups)
    assert (keys == k2).all() and np.abs(vals - v2).max() == 0.0, "the same prediction twice: zero paired difference"
    b = rng.normal(size=N)
    assert metrics.group_rank_ics(y, p, groups, b)[1].mean() == pytest.approx(metrics.partial_rank_ic(y, p, b, groups))
    assert len(metrics.group_rank_ics(y, np.zeros(N), groups)[0]) == 0, "a constant: no group is defined"


def test_partial_rank_ic_with_several_baselines(rng):
    groups = np.repeat(np.arange(N // 40), 40)
    b1, b2, extra = rng.normal(size=N), rng.normal(size=N), rng.normal(size=N)
    y = b1 + b2 + extra
    one = metrics.partial_rank_ic(y, b1 + b2, b1, groups)
    assert one > 0.3, "net of one baseline the other still counts"
    both = np.column_stack([b1, b2])
    assert abs(metrics.partial_rank_ic(y, b2 * rng.lognormal(0, 0.05, N), both, groups)) < 0.05, \
        "net of both baselines, either one plus noise has ~0 skill"
    assert metrics.partial_rank_ic(y, b1 + b2, b1[:, None], groups) == pytest.approx(one), "(n, 1) = 1-D"
    assert metrics.partial_rank_ic(y, extra, np.column_stack([b1, b2]), groups) > 0.5


def test_trivial_baseline_auc_block_ci(rng):
    days = np.repeat(np.arange(N // 20), 20)
    y = (rng.random(N) < 0.4).astype(float)
    a, lo, hi = metrics.auc_block_ci(y, rng.random(N), days)
    assert lo < 0.5 < hi, "a shuffled score: the CI contains 0.5"
    assert metrics.auc_block_ci(y, np.zeros(N), days) == (0.5, 0.5, 0.5), "a constant: exactly chance, no width"
    s = y + rng.normal(size=N)
    a, lo, hi = metrics.auc_block_ci(y, s, days)
    assert a == metrics.auc(y, s) and 0.5 < lo < a < hi
    # one resample equals the plain AUC of the explicitly resampled rows (same block draw)
    _, inv = np.unique(days, return_inverse=True)
    draw = np.random.default_rng(3).integers(0, N // 20, (1, N // 20))[0]
    rows = np.concatenate([np.where(inv == k)[0] for k in draw])
    one = metrics.auc_block_ci(y, s, days, n_boot=1, seed=3, level=0.5)
    assert one[1] == pytest.approx(metrics.auc(y[rows], s[rows]), abs=1e-12)
    assert np.isnan(metrics.auc_block_ci(y, s, np.zeros(N))[1]), "one block: no interval"
    assert np.isnan(metrics.auc_block_ci(np.ones(N), s, days)[0]), "one class: undefined"


def test_trivial_baseline_long_short_spreads(rng):
    y, groups = rng.normal(size=N), np.repeat(np.arange(N // 20), 20)
    assert metrics.long_short_spreads(y, np.zeros(N), groups)[1].size == 0, "a constant score ranks nothing"
    _, noise = metrics.long_short_spreads(y, rng.normal(size=N), groups)
    assert abs(noise.mean()) < 3.5 * noise.std() / np.sqrt(len(noise)), "an unrelated score has a spread around 0"
    keys, best = metrics.long_short_spreads(y, y, groups)
    assert len(keys) == N // 20 and best.min() > 0 and best.mean() > 10 * abs(noise.mean())
    assert np.allclose(metrics.long_short_spreads(y, -y, groups)[1], -best)       # the reversed ranking loses it
    with pytest.raises(ValueError, match="top_share"):
        metrics.long_short_spreads(y, y, groups, top_share=0.6)


def test_trivial_baseline_brier(rng):
    y = (rng.random(N) < 0.3).astype(float)
    assert metrics.brier(y, np.full(N, 0.5)) == pytest.approx(0.25), "a coin flip scores 0.25 whatever the labels"
    base = metrics.brier(y, np.full(N, y.mean()))
    assert base == pytest.approx(y.mean() * (1 - y.mean())), "the base rate scores p (1 - p), the bar to beat"
    assert metrics.brier(y, y) == 0.0 and np.isnan(metrics.brier(np.array([]), np.array([])))


def test_trivial_baseline_spearman_matrix(rng):
    a = rng.normal(size=(N, 3))
    m = metrics.spearman_matrix(a)
    assert np.allclose(np.diag(m), 1.0) and np.abs(m[~np.eye(3, dtype=bool)]).max() < 4 / np.sqrt(N)
    a[:, 2] = 2.0 * a[:, 0] ** 3                         # a monotone copy: rank correlation 1
    assert metrics.spearman_matrix(a)[0, 2] == pytest.approx(1.0)
    assert metrics.spearman_matrix(a)[0, 1] == pytest.approx(metrics.spearman(a[:, 0], a[:, 1]))
    assert np.isnan(metrics.spearman_matrix(np.column_stack([a[:, 0], np.ones(N)]))[0, 1])


def test_trivial_baseline_calibration_slope(rng):
    y, groups = rng.normal(size=N), np.repeat(np.arange(N // 20), 20)
    assert np.isnan(metrics.calibration_slope(y, np.zeros(N), groups)), "a constant prediction has no slope"
    assert abs(metrics.calibration_slope(y, rng.normal(size=N), groups)) < 0.06, "a shuffled prediction: ~0"
    assert metrics.calibration_slope(y, y, groups) == pytest.approx(1.0)
    assert metrics.calibration_slope(y, y / 2) == pytest.approx(2.0), "a prediction shrunk by half: slope 2"
    level = y + np.repeat(rng.normal(size=N // 20), 20)          # a per-group level the groups remove
    assert metrics.calibration_slope(level, y, groups) == pytest.approx(1.0)
