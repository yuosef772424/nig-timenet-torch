"""column_kernels: vectorised numpy kernels of the slow custom families and the cross-coin rank residual.

PURPOSE:  Rolling windows by chunked `sliding_window_view` reductions (`roll`), the Roll spread, variance ratio,
          Hurst and jump ratio kernels on them, and the row-wise rank residual of orth_natr; no rolling.apply.
TAGS:     column kernels, numpy, vectorised, rolling window, hurst, variance ratio, roll spread, jump, rank residual
PITFALLS: a window holding a NaN gives NaN (pandas min_periods = window); a chunk of windows is (chunk, w) floats, so
          RAM is bounded by CHUNK_BYTES, not by the series length; a kernel fills nothing (the caller applies the
          old fillna); ties in ranks get the average rank (pandas default).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-12
CHUNK_BYTES = 64_000_000

__all__ = ["roll", "roll_mean", "roll_var", "roll_sum", "roll_spread", "variance_ratio", "hurst", "jump_ratio",
           "rank_rows", "rank_residual", "EPS"]


def roll(x: np.ndarray, w: int, reducer) -> np.ndarray:
    """`reducer(windows (m, w)) -> (m, ...)` over every full window of `x` (1-D); the result has len(x) rows, the first
    w-1 are NaN. Done in chunks of rows so that a chunk of windows stays under CHUNK_BYTES."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = None
    step = max(1024, CHUNK_BYTES // (8 * max(w, 1)))
    for s in range(0, max(n - w + 1, 0), step):
        e = min(s + step, n - w + 1)
        r = np.asarray(reducer(sliding_window_view(x[s:e + w - 1], w)), dtype=np.float64)
        if out is None:
            out = np.full((n,) + r.shape[1:], np.nan)
        out[s + w - 1:e + w - 1] = r
    return out if out is not None else np.full(n, np.nan)


def roll_mean(x, w):
    return roll(x, w, lambda v: v.mean(axis=1))


def roll_sum(x, w):
    return roll(x, w, lambda v: v.sum(axis=1))


def roll_var(x, w):
    """Sample variance (ddof 1) of every window."""
    return roll(x, w, lambda v: v.var(axis=1, ddof=1))


def roll_spread(price_diff: np.ndarray, w: int) -> np.ndarray:
    """sqrt(max(-cov(d[:-1], d[1:]), 0)) over windows of w price changes (old ROLL_SPREAD kernel; NaN for w <= 2)."""
    if w <= 2:
        return np.full(len(price_diff), np.nan)

    def cov(v):
        a, b = v[:, :-1], v[:, 1:]
        return ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1) / (w - 2)

    return np.sqrt(np.clip(-roll(price_diff, w, cov), 0, None))


def _var_rows(v: np.ndarray) -> np.ndarray:
    return v.var(axis=1, ddof=1)


def _window_sums(v: np.ndarray, q: int) -> np.ndarray:
    """(m, w - q + 1) sums of q consecutive values inside each window."""
    cs = np.cumsum(v, axis=1)
    return cs[:, q - 1:] - np.concatenate([np.zeros((len(v), 1)), cs[:, :-q]], axis=1)


def variance_ratio(r: np.ndarray, w: int, q: int) -> np.ndarray:
    """Old `variance_ratio_stat` of every window of w returns: var(q-sums) / (q var(x)); NaN when the window is
    too short (w <= q) or its variance is <= EPS."""
    if w <= q:
        return np.full(len(r), np.nan)

    def vr(v):
        var1 = _var_rows(v)
        with np.errstate(invalid="ignore", divide="ignore"):
            res = _var_rows(_window_sums(v, q)) / (q * var1)
        return np.where(var1 <= EPS, np.nan, res)

    return roll(r, w, vr)


def hurst(r: np.ndarray, w: int, taus: tuple[int, ...]) -> np.ndarray:
    """Old `hurst_variance_scaling`: half the slope of log var(tau-sums) on log tau (taus with var <= EPS dropped, NaN
    when fewer than two remain), by the closed-form least squares slope."""
    taus = tuple(t for t in taus if t < w)
    lt = np.log(np.asarray(taus, dtype=np.float64))

    def log_var(v, t):
        var = _var_rows(_window_sums(v, t))
        return np.log(np.where(var > EPS, var, np.nan))

    def slope(v):
        lv = np.stack([log_var(v, t) for t in taus], axis=1)
        ok = np.isfinite(lv)
        n = ok.sum(1)
        sx, sy = (ok * lt).sum(1), np.where(ok, lv, 0.0).sum(1)
        sxy, sxx = (np.where(ok, lv, 0.0) * lt).sum(1), (ok * lt * lt).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            res = (n * sxy - sx * sy) / (n * sxx - sx * sx) / 2.0
        return np.where(n >= 2, res, np.nan)

    return roll(r, w, slope)


def jump_ratio(r: np.ndarray, w: int) -> np.ndarray:
    """max(RV - BV, 0) / RV clipped to [0, 1] over windows of w returns (RV sum of squares, BV bipower variation); NaN
    where RV is 0."""
    def parts(v):
        a = np.abs(v)
        rv = (v * v).sum(1)
        bv = np.pi / 2.0 * (w / (w - 1)) * (a[:, 1:] * a[:, :-1]).sum(1)
        return np.stack([rv, bv], axis=1)

    pb = roll(r, w, parts)
    rv, bv = pb[:, 0], pb[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.clip(np.clip(rv - bv, 0, None) / np.where(rv == 0, np.nan, rv), 0.0, 1.0)
    return out


def rank_rows(v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Average ranks (1 = smallest) along axis 1 among the `valid` entries of each row; invalid entries get NaN."""
    a = np.where(valid, v, np.inf)
    order = np.argsort(a, axis=1, kind="stable")
    s = np.take_along_axis(a, order, axis=1)
    idx = np.broadcast_to(np.arange(s.shape[1]), s.shape)
    first = np.ones(s.shape, dtype=bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    last = np.ones(s.shape, dtype=bool)
    last[:, :-1] = first[:, 1:]
    start = np.maximum.accumulate(np.where(first, idx, 0), axis=1)
    end = np.minimum.accumulate(np.where(last, idx, s.shape[1])[:, ::-1], axis=1)[:, ::-1]
    avg = (start + end) / 2.0 + 1.0
    out = np.empty_like(avg)
    np.put_along_axis(out, order, avg, axis=1)
    return np.where(valid, out, np.nan)


def rank_residual(y: np.ndarray, x: np.ndarray, min_n: int) -> np.ndarray:
    """Per row: rank(y) with its linear dependence on rank(x) removed, over the entries where both are finite, scaled by
    n / 2 (the old `_rank_residual`, all rows at once); NaN where fewer than min_n entries."""
    out = np.full(y.shape, np.nan)
    step = max(1, CHUNK_BYTES // (8 * 12 * max(y.shape[1], 1)))
    for s in range(0, y.shape[0], step):
        ys, xs = y[s:s + step], x[s:s + step]
        m = np.isfinite(ys) & np.isfinite(xs)
        n = m.sum(1, keepdims=True)
        ry, rx = rank_rows(ys, m), rank_rows(xs, m)
        with np.errstate(invalid="ignore", divide="ignore"):
            ry_c = np.where(m, ry - np.nansum(ry, 1, keepdims=True) / n, 0.0)
            rx_c = np.where(m, rx - np.nansum(rx, 1, keepdims=True) / n, 0.0)
            denom = (rx_c * rx_c).sum(1, keepdims=True)
            beta = np.where(denom > 0, (rx_c * ry_c).sum(1, keepdims=True) / denom, 0.0)
            res = (ry_c - beta * rx_c) / (n / 2.0)
        out[s:s + step] = np.where(m & (n >= min_n), res, np.nan)
    return out
