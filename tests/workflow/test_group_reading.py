"""group_reading (workflow/panel_report.py) on a tiny table with a planted answer."""

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.core.schema import reg_label_key
from nig_timenet_torch.data_io.synthetic import oracle_keys
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.workflow.panel_report import group_reading

N_TS, N_COINS = 40, 6


def _fixture():
    rng = np.random.default_rng(0)
    n = N_TS * N_COINS
    ts = np.repeat(np.arange(N_TS), N_COINS)
    group = np.repeat((np.arange(N_TS) >= N_TS // 2).astype(int), N_COINS)          # regime 0 then regime 1
    signal = rng.standard_normal(n)
    y = np.where(group == 0, signal, -signal) + 0.5 * rng.standard_normal(n)        # the sign flips with the group
    ds = {reg_label_key("close"): y.astype(np.float32), oracle_keys("close")[0]: np.where(group == 0, signal, -signal),
          "oracle_regime_id": group}
    mu = head_spec("nig_regression", "close").output_keys["mu"]
    stamps = pd.to_datetime(ts * 3600 * 10**9, utc=True)
    table = pd.DataFrame({"timestamp": stamps, mu: signal})                          # a model that ignores the regime
    return table, ds


def test_a_regime_blind_model_scores_plus_and_minus_the_oracle_inside_the_groups_and_zero_pooled():
    table, ds = _fixture()
    rd = group_reading(table, ds, np.arange(len(table)), "oracle_regime_id")
    assert set(rd) == {"0", "1", "pooled"} and rd["0"]["rows"] == rd["1"]["rows"] == N_TS // 2 * N_COINS
    assert rd["0"]["timestamps"] == N_TS // 2
    assert rd["0"]["ratio"] == pytest.approx(1.0, abs=1e-6) and rd["1"]["ratio"] == pytest.approx(-1.0, abs=1e-6)
    assert rd["0"]["oracle_rank_ic"] > 0.5 and abs(rd["pooled"]["model_rank_ic"]) < 0.1
    assert rd["pooled"]["oracle_rank_ic"] > 0.5


def test_rows_outside_idx_and_missing_columns_are_refused():
    table, ds = _fixture()
    sub = np.arange(0, len(table), 2)
    half = group_reading(table.iloc[sub].reset_index(drop=True), ds, sub, "oracle_regime_id")
    assert half["pooled"]["rows"] == len(sub)
    with pytest.raises(ValueError, match="rows"):
        group_reading(table, ds, sub, "oracle_regime_id")
    with pytest.raises(KeyError, match="nope"):
        group_reading(table, ds, np.arange(len(table)), "nope")
