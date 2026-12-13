"""target_report: what a target looks like per role, and what a model that learned nothing already scores.

PURPOSE:  `target_report(view, index, values) -> {role: stats}`: n, mean, std, base rates of the sign and the trivial
          baselines (rule C1: always-up and best-constant accuracy, zero-forecast and mean-forecast MAE / RMSE).
TAGS:     target report, base rate, trivial baseline, always up, zero forecast, rule C1, per role, P4
PITFALLS: `values` is one target OUTPUT over the FrameView rows (a column file, one output), read at each sample's
          anchor; NaN values are counted (`n_nan`) and left out of every statistic; "up" means value > 0, so a zero
          target counts in `zero`, not in `up` (a direction target of +1 / -1 / 0 reads the same way).
"""

import numpy as np

from nig_timenet_torch.core.data_channel import SampleIndex

__all__ = ["target_report"]


def _stats(y: np.ndarray, n_nan: int) -> dict:
    n = len(y)
    if n == 0:
        return {"n": 0, "n_nan": n_nan}
    up, down = float((y > 0).mean()), float((y < 0).mean())
    return {"n": n, "n_nan": n_nan, "mean": float(y.mean()), "std": float(y.std()),
            "up": up, "down": down, "zero": float((y == 0).mean()),
            "always_up_accuracy": up, "best_constant_accuracy": max(up, down),
            "zero_forecast_mae": float(np.abs(y).mean()), "zero_forecast_rmse": float(np.sqrt((y ** 2).mean())),
            "mean_forecast_mae": float(np.abs(y - y.mean()).mean())}


def target_report(view, index: SampleIndex, values: np.ndarray) -> dict[str, dict]:
    """Per role of `index`: statistics of `values` (float array over the rows of `view`) at the roles' anchors."""
    values = np.asarray(values, dtype=np.float64)
    rows = getattr(view, "n", None)
    if values.ndim != 1 or (rows is not None and len(values) != rows):
        raise ValueError(f"values must be 1-D over the {rows} rows of the view, got shape {values.shape}")
    out = {}
    for role, pos in index.roles.items():
        y = values[index.anchor[pos]]
        out[role] = _stats(y[~np.isnan(y)], int(np.isnan(y).sum()))
    return out
