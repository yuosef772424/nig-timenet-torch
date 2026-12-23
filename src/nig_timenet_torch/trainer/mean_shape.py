"""PURPOSE: Log-only diagnostics of every NIG mean at validation (balance-collapse-001): the share of rows predicted
    up next to the label's, and the calibration slope of the label on the mean (inside the timestamp when known).
TAGS: direction lean, up share, calibration slope, mean collapse, over dispersion, validation logs, diagnostics, epoch
PITFALLS: log-only: nothing here enters a loss or the selection metric; keys are ``mean_up_<target>``,
    ``label_up_<target>`` and ``mean_slope_<target>`` (the trainer prefixes ``val_``); a slope > 1 = the mean is shrunk,
    < 1 = noisier than its information; with ``groups`` None the slope also measures the level, so read it on
    cross-section runs.
"""

import torch

from nig_timenet_torch.stats import metrics

__all__ = ["mean_shape_logs"]


def mean_shape_logs(outputs: dict, y: dict, targets_cfg: dict, groups: torch.Tensor | None = None) -> dict[str, float]:
    """The three diagnostics per target of the RESOLVED ``targets_cfg`` that has a NIG mean (``mu``); others skip."""
    g = None if groups is None else groups.detach().cpu().numpy().reshape(-1)
    logs = {}
    for name, cfg in targets_cfg.items():
        mu_key = cfg["output_keys"].get("mu")
        if mu_key is None or mu_key not in outputs or cfg["true_key"] not in y:      # a NIG mean only
            continue
        mu = outputs[mu_key].detach().float().cpu().numpy().reshape(-1)
        lab = y[cfg["true_key"]].detach().float().cpu().numpy().reshape(-1)
        logs[f"mean_up_{name}"] = float((mu > 0).mean())
        logs[f"label_up_{name}"] = float((lab > 0).mean())
        logs[f"mean_slope_{name}"] = metrics.calibration_slope(lab, mu, g)
    return logs
