"""The single owner of every metric this project computes (C7; BUILD_PLAN.md P21). Pure numpy — no torch.

PURPOSE: Every metric of the project in one module (AUC, rank IC and partial rank IC, R^2, calibration, intervals,
    sharpness, confidence-error gap, block-bootstrap CI), each with its trivial baseline stated and tested (rule C1).
TAGS: metrics, auc, rank ic, calibration, coverage, bootstrap, trivial baseline
PITFALLS: NaN rows are dropped pairwise and an undefined metric returns nan, never 0; bootstrap CIs resample
    rows or blocks only, so serial dependence between blocks is not covered.

Shared NaN policy: rows where ANY input is NaN are dropped first (pairwise); a metric that is undefined on what is
left returns ``float("nan")`` instead of raising. Ties are always handled by average ranks.
"""

import math

import numpy as np

__all__ = ["auc", "rank_ic", "pearson", "spearman", "wilson_interval", "pinball_loss", "ece", "ece_bins", "mae",
           "average_ranks", "r2", "confidence_error_spearman", "confidence_error_gap", "width_below_share",
           "interval_coverage", "block_bootstrap_ci", "partial_rank_ic", "rank_ic_se", "within_group_spearman",
           "group_rank_ics", "auc_block_ci", "long_short_spreads", "brier", "spearman_matrix", "calibration_slope"]


def _clean(*arrays: np.ndarray) -> list[np.ndarray]:
    arrays = [np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays]
    n = {a.shape[0] for a in arrays}
    if len(n) != 1:
        raise ValueError(f"length mismatch: {[a.shape[0] for a in arrays]}")
    keep = np.ones(arrays[0].shape[0], dtype=bool)
    for a in arrays:
        keep &= ~np.isnan(a)
    return [a[keep] for a in arrays]


def average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values all get the mean of their ranks. NaN: caller must drop them first."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    boundaries = np.flatnonzero(np.diff(xs) != 0) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [x.shape[0]]])
    ranks = np.empty(x.shape[0], dtype=np.float64)
    ranks[order] = np.repeat(0.5 * (starts + ends - 1) + 1.0, ends - starts)
    return ranks


def _ranks_in_groups(x: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """``average_ranks`` of every run ``x[starts[i] : starts[i] + sizes[i]]`` in one sort (the runs tile ``x``)."""
    if x.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    code = np.repeat(np.arange(starts.shape[0]), sizes)
    order = np.lexsort((x, code))                        # stable, and the runs keep their place
    xs = x[order]
    with np.errstate(invalid="ignore"):                  # inf - inf between two runs
        new = np.diff(xs) != 0
    new[starts[1:] - 1] = True
    first = np.concatenate([[0], np.flatnonzero(new) + 1])
    last = np.concatenate([first[1:], [x.shape[0]]])
    ranks = np.empty(x.shape[0], dtype=np.float64)
    ranks[order] = np.repeat(0.5 * (first + last - 1) + 1.0, last - first)
    return ranks - np.repeat(starts, sizes)


def spearman_matrix(a: np.ndarray) -> np.ndarray:
    """(k, k) Spearman rho between the k COLUMNS of ``a`` (n, k): Pearson on the columns' average ranks; rows with a
    NaN anywhere are dropped; a constant column gives NaN in its row and column. TRIVIAL: independent columns give
    off-diagonal values around 0 (sd ~ 1 / sqrt(n)); a column with itself (the diagonal) is 1."""
    a = np.asarray(a, dtype=np.float64)
    a = a[~np.isnan(a).any(axis=1)]
    if a.shape[0] < 2:
        return np.full((a.shape[1], a.shape[1]), np.nan)
    r = np.column_stack([average_ranks(a[:, j]) for j in range(a.shape[1])])
    r -= r.mean(axis=0)
    sd = np.sqrt((r * r).sum(axis=0))
    z = np.divide(r, sd, out=np.full_like(r, np.nan), where=sd > 0)
    return z.T @ z


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC AUC (Mann-Whitney U with average ranks: a tied pos/neg pair counts 1/2). NaN if one class is empty."""
    y, s = _clean(y_true, y_score)
    pos = y > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = average_ranks(s)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r. NaN if fewer than 2 rows or either side is constant."""
    a, b = _clean(a, b)
    if a.shape[0] < 2:
        return float("nan")
    da, db = a - a.mean(), b - b.mean()
    den = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    return float((da * db).sum() / den) if den > 0 else float("nan")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho = Pearson on average ranks (ties averaged). NaN as pearson."""
    a, b = _clean(a, b)
    if a.shape[0] < 2:
        return float("nan")
    return pearson(average_ranks(a), average_ranks(b))


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray | None = None) -> float:
    """Rank IC. With ``groups`` (e.g. timestamps): mean over groups of the within-group Spearman (cross-sectional);
    groups where it is NaN (< 2 rows or constant) are skipped; NaN if no group is defined. Without: plain Spearman."""
    if groups is None:
        return spearman(y_true, y_pred)
    ics = _group_spearman_items(y_true, y_pred, groups)[1]
    return float(np.mean(ics)) if ics else float("nan")


def _group_split(g: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """(group ids, row indices of each group): one sort instead of a boolean mask per group (O(n) vs O(n * groups))."""
    order = np.argsort(g, kind="stable")
    keys, starts = np.unique(g[order], return_index=True)
    return keys, (np.split(order, starts[1:]) if order.shape[0] else [])


def _group_spearman_items(a, b, groups) -> tuple[list, list[float]]:
    """(group ids, values) of the defined (non-NaN) Spearman of ``a`` vs ``b`` inside each group: ``spearman`` of every
    group, in one pass. Bit-equal to the loop: average ranks are multiples of 1/2, so every sum below is exact."""
    y = np.asarray(a, dtype=np.float64).reshape(-1)
    p = np.asarray(b, dtype=np.float64).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    if not (y.shape == p.shape == g.shape):
        raise ValueError("y_true, y_pred and groups must have the same length")
    keep = ~(np.isnan(y) | np.isnan(p))
    order = np.flatnonzero(keep)[np.argsort(g[keep], kind="stable")]
    if order.shape[0] == 0:
        return [], []
    keys, starts = np.unique(g[order], return_index=True)
    n = np.diff(np.append(starts, order.shape[0]))
    mid = np.repeat((n + 1) / 2.0, n)
    ry, rp = (_ranks_in_groups(v[order], starts, n) - mid for v in (y, p))
    cov, vy, vp = (np.add.reduceat(v, starts) for v in (ry * rp, ry * ry, rp * rp))
    ok = (vy > 0) & (vp > 0)                             # one row or a constant side: undefined
    return list(keys[ok]), (cov[ok] / np.sqrt(vy[ok] * vp[ok])).tolist()


def calibration_slope(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray | None = None) -> float:
    """OLS slope of ``y_true`` on ``y_pred`` (inside each group when ``groups`` is given: both demeaned by group).
    1 = the prediction's spread matches its information; > 1 = shrunk toward the mean (collapse); < 1 = more spread
    than its information supports (noise). TRIVIAL: a constant prediction -> nan (undefined); a shuffled one -> ~0;
    y itself -> 1; y / 2 -> 2."""
    y, p = _clean(y_true, y_pred)
    if groups is not None:
        g = np.asarray(groups).reshape(-1)
        keep = ~(np.isnan(np.asarray(y_true, np.float64).reshape(-1)) | np.isnan(np.asarray(y_pred, np.float64)
                                                                               .reshape(-1)))
        _, inv = np.unique(g[keep], return_inverse=True)
        n = np.bincount(inv)
        y, p = y - (np.bincount(inv, y) / n)[inv], p - (np.bincount(inv, p) / n)[inv]
    else:
        y, p = y - y.mean() if y.size else y, p - p.mean() if p.size else p
    d = float((p * p).sum())
    return float((p * y).sum() / d) if d > 1e-300 else float("nan")


def group_rank_ics(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray,
                   baseline: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(group ids, values): the per-group terms whose mean is ``rank_ic`` (``baseline`` None) or ``partial_rank_ic``
    (net of ``baseline``), for pairing two predictions by group or a block CI over groups. TRIVIAL: a shuffled
    prediction gives terms centred on 0; the same prediction twice a paired difference of exactly 0. NaN policy: as
    ``rank_ic`` / ``partial_rank_ic`` (undefined groups left out; none defined -> two empty arrays)."""
    keys, vals = (_group_spearman_items(y_true, y_pred, groups) if baseline is None
                  else _partial_items(y_true, y_pred, baseline, groups))
    return np.asarray(keys), np.asarray(vals, dtype=np.float64)


def rank_ic_se(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> tuple[float, float, int]:
    """(rank IC by group, its standard error, number of groups): the mean of the within-group Spearmans (as
    ``rank_ic``) and sd / sqrt(n) of those per-group values (groups treated as independent). TRIVIAL: a shuffled
    prediction scores ~0 with |IC| < 3 se at the usual rate (the leakage canary of MODEL_DEV_PROTOCOL section 2).
    (nan, nan, 0) if no group is defined; se is nan with one group."""
    ics = _group_spearman_items(y_true, y_pred, groups)[1]
    if not ics:
        return float("nan"), float("nan"), 0
    v = np.asarray(ics)
    se = float(v.std(ddof=1) / math.sqrt(v.shape[0])) if v.shape[0] > 1 else float("nan")
    return float(v.mean()), se, int(v.shape[0])


def long_short_spreads(y_true: np.ndarray, score: np.ndarray, groups: np.ndarray,
                       top_share: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """(group ids, values): inside each group (a timestamp), the mean of ``y_true`` over the top-k rows by ``score``
    minus the mean over the bottom-k rows, halved (half a unit long, half a unit short); k = max(1,
    round(top_share * rows)). TRIVIAL: a score unrelated to ``y_true`` gives values centred on 0; ``score = y_true``
    the largest value a ranking can reach. Rows with a NaN are dropped; a group with fewer than 2 k rows or a
    constant score is left out (no ranking); none defined -> two empty arrays."""
    if not 0.0 < top_share <= 0.5:
        raise ValueError("top_share must be in (0, 0.5]")
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    if not (y.shape == s.shape == g.shape):
        raise ValueError("y_true, score and groups must have the same length")
    keep = ~(np.isnan(y) | np.isnan(s))
    y, s, g = y[keep], s[keep], g[keep]
    keys, vals = [], []
    for key, ix in zip(*_group_split(g), strict=True):
        k = max(1, int(round(top_share * ix.shape[0])))
        sg = s[ix]
        if ix.shape[0] < 2 * k or sg.max() == sg.min():
            continue
        order = ix[np.argsort(sg, kind="stable")]
        keys.append(key)
        vals.append((y[order[-k:]].mean() - y[order[:k]].mean()) / 2.0)
    return np.asarray(keys), np.asarray(vals, dtype=np.float64)


def within_group_spearman(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> float:
    """Mean over groups (e.g. coins) of the Spearman of ``a`` vs ``b`` inside the group: the ordering a coin's own
    rows share, so a coin's scale cannot fake it. TRIVIAL: an unrelated ``b`` scores ~0, a constant ``b`` is
    undefined in every group (NaN). Groups where it is NaN are skipped; NaN if none is defined."""
    vals = _group_spearman_items(a, b, groups)[1]
    return float(np.mean(vals)) if vals else float("nan")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. (nan, nan) if n == 0."""
    if n <= 0:
        return float("nan"), float("nan")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, n], got {successes}/{n}")
    p = successes / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """mean(max(q (y - p), (q - 1)(y - p))). NaN if no rows."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    y, p = _clean(y_true, y_pred)
    if y.shape[0] == 0:
        return float("nan")
    e = y - p
    return float(np.maximum(quantile * e, (quantile - 1.0) * e).mean())


def ece_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """(counts, mean_label, mean_prob) per equal-width bin on [0, 1]; prob == 1.0 falls in the last bin, probs are
    clipped to [0, 1]; empty bins have NaN means."""
    y, p = _clean(y_true, y_prob)
    p = np.clip(p, 0.0, 1.0)
    idx = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_y = np.bincount(idx, weights=y, minlength=n_bins) / counts
        mean_p = np.bincount(idx, weights=p, minlength=n_bins) / counts
    return counts, mean_y, mean_p


def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, sum_b (n_b / N) |mean_label_b - mean_prob_b| over non-empty bins. NaN if no rows."""
    counts, mean_y, mean_p = ece_bins(y_true, y_prob, n_bins)
    total = counts.sum()
    if total == 0:
        return float("nan")
    nz = counts > 0
    return float((counts[nz] / total * np.abs(mean_y[nz] - mean_p[nz])).sum())


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score, mean (p - y)^2 for a binary label y in {0, 1} and a probability p (clipped to [0, 1]). NaN if no
    rows."""
    y, p = _clean(y_true, y_prob)
    return float(np.square(np.clip(p, 0.0, 1.0) - y).mean()) if y.shape[0] else float("nan")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """mean |y - p|. NaN if no rows."""
    y, p = _clean(y_true, y_pred)
    return float(np.abs(y - p).mean()) if y.shape[0] else float("nan")


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination 1 - SS_res / SS_tot (on the rows kept after the NaN policy). NaN if no rows or if
    y is constant (SS_tot = 0). Trivial baseline: predicting mean(y) scores exactly 0."""
    y, p = _clean(y_true, y_pred)
    ss = float(((y - y.mean()) ** 2).sum()) if y.shape[0] else 0.0
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else float("nan")


def _confidence_bins(abs_error, confidence, groups, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bin, normalised error, original row index) per kept row. Within each group (coin) the confidence is cut into
    ``n_bins`` equal-count bins by average rank (bin 0 = least confident; a constant confidence puts the whole group
    in ONE middle bin) and |error| is divided by the group's mean |error|, so a coin's own error scale cannot fake a
    pattern. Groups with fewer than ``n_bins`` rows or a zero mean error are skipped."""
    e, c = _clean(abs_error, confidence)
    g = np.asarray(groups).reshape(-1)
    if g.shape[0] != np.asarray(abs_error).reshape(-1).shape[0]:
        raise ValueError("abs_error, confidence and groups must have the same length")
    keep = ~(np.isnan(np.asarray(abs_error, dtype=np.float64).reshape(-1))
             | np.isnan(np.asarray(confidence, dtype=np.float64).reshape(-1)))
    g, rows = g[keep], np.flatnonzero(keep)
    bins, norm, kept = [], [], []
    for k in np.unique(g):
        m = g == k
        if m.sum() < n_bins or e[m].mean() <= 0:
            continue
        r = average_ranks(c[m])
        bins.append(np.minimum(((r - 0.5) / m.sum() * n_bins).astype(np.int64), n_bins - 1))
        norm.append(e[m] / e[m].mean())
        kept.append(rows[m])
    if not bins:
        return np.empty(0, dtype=np.int64), np.empty(0), np.empty(0, dtype=np.int64)
    return np.concatenate(bins), np.concatenate(norm), np.concatenate(kept)


def _bin_means(bins: np.ndarray, norm: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(bins, minlength=n_bins)
    sums = np.bincount(bins, weights=norm, minlength=n_bins)
    nz = counts > 0
    return np.flatnonzero(nz).astype(np.float64), sums[nz] / counts[nz]


def confidence_error_spearman(abs_error: np.ndarray, confidence: np.ndarray, groups: np.ndarray,
                              n_bins: int = 10) -> float:
    """T-conf (ROADMAP Targets): Spearman of the within-group confidence bin vs the mean normalised |error| of that
    bin. A meaningful confidence gives <= -0.8 (more confident = smaller error). A confidence that carries no order
    (constant), a result with fewer than 2 non-empty bins, or equal error in every bin scores exactly 0.0 (no
    evidence), not NaN. NaN if no
    group is usable."""
    bins, norm, _ = _confidence_bins(abs_error, confidence, groups, n_bins)
    if bins.shape[0] == 0:
        return float("nan")
    x, y = _bin_means(bins, norm, n_bins)
    return 0.0 if x.shape[0] < 2 or np.ptp(y) == 0 else spearman(x, y)


def confidence_error_gap(abs_error: np.ndarray, confidence: np.ndarray, groups: np.ndarray, n_bins: int = 10,
                         n_boot: int = 200, seed: int = 0, blocks: np.ndarray | None = None
                         ) -> tuple[float, float, float]:
    """(gap, lo, hi): mean normalised |error| of the least-confident bin minus that of the most-confident bin
    (positive = confidence helps), with a 95 % percentile bootstrap interval. ``blocks`` None: over rows (iid: it
    ignores time dependence, so it is optimistic, B-025); ``blocks`` (one id per row, e.g. the calendar day): whole
    blocks are resampled, so rows that move together are not counted as independent. (nan, nan, nan) if no group is
    usable; a constant confidence gives (0, 0, 0)."""
    bins, norm, rows = _confidence_bins(abs_error, confidence, groups, n_bins)
    if bins.shape[0] == 0:
        return float("nan"), float("nan"), float("nan")
    if blocks is not None:
        return _block_gap(bins, norm, np.asarray(blocks).reshape(-1)[rows], n_bins, n_boot, seed)

    def gap(b, v):
        lo_m, hi_m = (v[b == 0], v[b == n_bins - 1])
        return float(lo_m.mean() - hi_m.mean()) if lo_m.size and hi_m.size else 0.0

    rng = np.random.default_rng(seed)
    n = bins.shape[0]
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        boots.append(gap(bins[ix], norm[ix]))
    return gap(bins, norm), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _block_gap(bins, norm, blocks, n_bins: int, n_boot: int, seed: int) -> tuple[float, float, float]:
    """The confidence-error gap with a block percentile bootstrap: per block the sums and counts of the bottom and top
    bins, blocks resampled with replacement (a constant confidence has empty end bins: (0, 0, 0))."""
    _, inv = np.unique(blocks, return_inverse=True)
    nb = int(inv.max()) + 1
    (s0, c0), (s1, c1) = [(np.bincount(inv, weights=np.where(bins == b, norm, 0.0), minlength=nb),
                           np.bincount(inv, weights=(bins == b).astype(np.float64), minlength=nb))
                          for b in (0, n_bins - 1)]
    if c0.sum() == 0 or c1.sum() == 0:
        return 0.0, 0.0, 0.0
    gap = float(s0.sum() / c0.sum() - s1.sum() / c1.sum())
    ix = np.random.default_rng(seed).integers(0, nb, (n_boot, nb))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = s0[ix].sum(axis=1) / c0[ix].sum(axis=1) - s1[ix].sum(axis=1) / c1[ix].sum(axis=1)
    boots = boots[np.isfinite(boots)]
    if boots.shape[0] == 0:
        return gap, float("nan"), float("nan")
    return gap, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def width_below_share(width: np.ndarray, range_: np.ndarray) -> float:
    """T-sharp part 1: share of rows with width < range_. TRIVIAL: a zero width scores 1.0 for any model, so this is
    never read without ``interval_coverage``. NaN if no rows."""
    w, r = _clean(width, range_)
    return float((w < r).mean()) if w.shape[0] else float("nan")


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of rows with lower <= y <= upper. TRIVIAL: an infinite interval scores 1.0, a zero-width one ~0.
    NaN if no rows."""
    y, lo, hi = _clean(y_true, lower, upper)
    return float(((y >= lo) & (y <= hi)).mean()) if y.shape[0] else float("nan")


def block_bootstrap_ci(values: np.ndarray, blocks: np.ndarray, level: float = 0.95, n_boot: int = 500,
                       seed: int = 0) -> tuple[float, float, float]:
    """(mean, lo, hi): the mean of ``values`` with a percentile CI from resampling whole BLOCKS (rows sharing a
    block id, e.g. the same calendar day) with replacement, so rows that move together (coins on one day) are not
    counted as independent. TRIVIAL: zero-mean noise has a CI around 0 (it contains 0 at the stated rate); a
    constant series has a zero-width CI. NaN values are dropped; fewer than 2 blocks -> (mean, nan, nan); no rows ->
    all nan. This ignores serial dependence BETWEEN blocks (use blocks at least as long as the dependence)."""
    v, b = np.asarray(values, dtype=np.float64).reshape(-1), np.asarray(blocks).reshape(-1)
    if v.shape[0] != b.shape[0]:
        raise ValueError(f"length mismatch: {v.shape[0]} values, {b.shape[0]} blocks")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    keep = ~np.isnan(v)
    v, b = v[keep], b[keep]
    if v.shape[0] == 0:
        return float("nan"), float("nan"), float("nan")
    _, inv = np.unique(b, return_inverse=True)
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv).astype(np.float64)
    mean = float(v.mean())
    if sums.shape[0] < 2:
        return mean, float("nan"), float("nan")
    ix = np.random.default_rng(seed).integers(0, sums.shape[0], (n_boot, sums.shape[0]))
    boots = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
    tail = 100.0 * (1.0 - level) / 2.0
    return mean, float(np.percentile(boots, tail)), float(np.percentile(boots, 100.0 - tail))


def _residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a`` minus its least-squares fit on ``b`` (both centred): a line for 1-D ``b``, a plane for 2-D (n, k)."""
    if b.ndim == 2:
        a, b = a - a.mean(), b - b.mean(axis=0)
        r = a - b @ np.linalg.lstsq(b, a, rcond=None)[0]
        return r if float(r @ r) > 1e-18 * float(a @ a) else np.zeros_like(r)  # exact fit -> undefined, as 1-D
    a, b = a - a.mean(), b - b.mean()
    bb = float(b @ b)
    return a - (float(a @ b) / bb) * b if bb > 0 else a


def _partial_items(y_true, y_pred, baseline, groups) -> tuple[list, list[float]]:
    """(group ids, values) of the per-group partial Spearman of ``partial_rank_ic`` (groups with >= 4 rows)."""
    y, p, g = np.asarray(y_true, np.float64).ravel(), np.asarray(y_pred, np.float64).ravel(), np.ravel(groups)
    b = b if (b := np.asarray(baseline, dtype=np.float64)).ndim == 2 else b.ravel()
    if not (y.shape[0] == p.shape[0] == b.shape[0] == g.shape[0] and y.ndim == p.ndim == 1):
        raise ValueError("y_true, y_pred, baseline and groups must have the same length")
    keep = ~(np.isnan(y) | np.isnan(p) | (np.isnan(b) if b.ndim == 1 else np.isnan(b).any(axis=1)))
    order = np.flatnonzero(keep)[np.argsort(g[keep], kind="stable")]
    if order.shape[0] == 0:
        return [], []
    ids, starts = np.unique(g[order], return_index=True)
    n = np.diff(np.append(starts, order.shape[0]))
    ry, rp = (_ranks_in_groups(v[order], starts, n) for v in (y, p))
    rb = (_ranks_in_groups(b[order], starts, n) if b.ndim == 1
          else np.column_stack([_ranks_in_groups(c, starts, n) for c in b[order].T]))
    keys, vals = [], []
    for k, s, m in zip(ids, starts, n, strict=True):
        if m < 4:
            continue
        ix = slice(s, s + m)
        v = pearson(_residual(ry[ix], rb[ix]), _residual(rp[ix], rb[ix]))
        if not math.isnan(v):
            keys.append(k)
            vals.append(v)
    return keys, vals


def partial_rank_ic(y_true: np.ndarray, y_pred: np.ndarray, baseline: np.ndarray, groups: np.ndarray) -> float:
    """Rank IC of ``y_pred`` NET of ``baseline``: per group (e.g. timestamp) the Pearson correlation of the ranks of
    ``y_true`` and of ``y_pred``, each with its linear dependence on the ranks of ``baseline`` removed (a partial
    Spearman); the mean over groups with >= 4 rows. ``baseline`` is 1-D, or 2-D (n, k) to remove several baselines at
    once (least squares on their ranks). TRIVIAL: the baseline plus noise scores ~0 and a prediction with the
    baseline's own ranks is undefined (NaN), so only information beyond the baseline counts (rule C1: the volatility
    baseline of the high / low heads). NaN rows dropped; NaN if no group is defined."""
    vals = _partial_items(y_true, y_pred, baseline, groups)[1]
    return float(np.mean(vals)) if vals else float("nan")


def auc_block_ci(y_true: np.ndarray, y_score: np.ndarray, blocks: np.ndarray, level: float = 0.95,
                 n_boot: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """(auc, lo, hi): ``auc`` with a percentile CI from resampling whole BLOCKS (e.g. days) with replacement; each
    resample is the exact weighted Mann-Whitney AUC (ties count 1/2). TRIVIAL: a shuffled score has AUC ~0.5 with a
    CI that contains 0.5; a constant score is exactly 0.5 with a zero-width CI. NaN rows dropped; fewer than 2
    blocks -> (auc, nan, nan); one class empty -> all nan."""
    y, s, b = np.asarray(y_true, np.float64).ravel(), np.asarray(y_score, np.float64).ravel(), np.ravel(blocks)
    if not (y.shape == s.shape == b.shape and 0.0 < level < 1.0):
        raise ValueError("y_true, y_score and blocks must have the same length and level must be in (0, 1)")
    keep = ~(np.isnan(y) | np.isnan(s))
    y, s, b = y[keep], s[keep], b[keep]
    point, nan = auc(y, s), float("nan")
    n_blocks = int((inv := np.unique(b, return_inverse=True)[1]).max()) + 1 if b.shape[0] else 0
    if math.isnan(point) or n_blocks < 2:
        return point, nan, nan
    order = np.argsort(s, kind="mergesort")
    tie = np.concatenate([[0], np.cumsum(np.diff(s[order]) != 0)])
    pos, inv = (y[order] > 0.5).astype(np.float64), inv[order]
    ix = np.random.default_rng(seed).integers(0, n_blocks, (n_boot, n_blocks))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(ix[i], minlength=n_blocks).astype(np.float64)[inv]
        gp, gn = np.bincount(tie, w * pos), np.bincount(tie, w * (1.0 - pos))
        den = gp.sum() * gn.sum()
        boots[i] = float((gp * (np.cumsum(gn) - 0.5 * gn)).sum() / den) if den > 0 else np.nan
    tail = 100.0 * (1.0 - level) / 2.0
    return point, float(np.nanpercentile(boots, tail)), float(np.nanpercentile(boots, 100.0 - tail))
