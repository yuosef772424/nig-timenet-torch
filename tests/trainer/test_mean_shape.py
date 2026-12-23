"""trainer.mean_shape: the log-only lean and calibration-slope diagnostics of the NIG means."""

import numpy as np
import torch

from nig_timenet_torch.trainer.mean_shape import mean_shape_logs

CFG = {"close": {"task_type": "evidential", "true_key": "y_close_reg", "output_keys": {"mu": "mu_close"}},
       "close_cls": {"task_type": "classification", "true_key": "y_close_class", "output_keys": {"logits": "p"}}}


def test_lean_and_slope_of_a_shrunk_leaning_mean():
    rng = np.random.default_rng(0)
    y = torch.tensor(rng.normal(size=2000), dtype=torch.float32)
    groups = torch.arange(2000) // 20
    mu = 0.5 * y + 10.0                                   # shrunk by half, everything up
    logs = mean_shape_logs({"mu_close": mu, "p": torch.rand(2000)}, {"y_close_reg": y, "y_close_class": y > 0},
                           CFG, groups)
    assert set(logs) == {"mean_up_close", "label_up_close", "mean_slope_close"}, "only the evidential target"
    assert logs["mean_up_close"] == 1.0 and 0.4 < logs["label_up_close"] < 0.6
    assert abs(logs["mean_slope_close"] - 2.0) < 1e-4


def test_a_missing_output_is_skipped():
    assert mean_shape_logs({}, {"y_close_reg": torch.zeros(3)}, CFG) == {}
