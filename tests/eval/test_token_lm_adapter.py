"""The token-LM adapter and check: the 4 h bars follow the lab's convention, the label is rebuilt from the candles, the
run kinds map their columns, and the whole battery and the check run on the result."""

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.eval.battery import full_battery
from nig_timenet_torch.eval.token_lm_adapter import (
    bars_4h,
    load_run,
    price_panel,
    run_battery_table,
    run_kind,
    split_folds,
)
from nig_timenet_torch.eval.token_lm_check import check_report

COINS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")


def _candles(n_hours: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, n_hours)))
    ts = pd.date_range("2024-01-01", periods=n_hours, freq="1h", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close, "low": close, "close": close,
                         "volume": 1.0})


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    for i, c in enumerate(COINS):
        _candles(24 * 120, i).to_parquet(d / f"{c}.parquet")
    return d


@pytest.fixture(scope="module")
def prices(raw):
    return price_panel(raw)


def _preds(prices, fold_starts, *, cols=("mu", "sd"), seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for f, start in enumerate(fold_starts):
        t = prices[(prices["time"] >= start) & (prices["time"] < start + pd.Timedelta(days=12))][["time", "coin"]]
        d = t.copy().reset_index(drop=True)
        d["mu"] = rng.normal(0, 0.001, len(d))
        d["sd"] = 0.01 + 0.002 * rng.random(len(d))
        d["lp"] = np.log(rng.uniform(0.0005, 0.002, len(d)))
        d["fold"] = f
        parts.append(d[[*cols, "time", "coin", "fold"] + (["lp"] if "lp" not in cols else [])])
    return pd.concat(parts, ignore_index=True)


def test_bars_4h_index_is_the_close_and_incomplete_bars_are_dropped(raw):
    d = pd.read_parquet(raw / "AAAUSDT.parquet").iloc[:-2]          # the last bar has 2 of 4 candles
    p = raw.parent / "cut.parquet"
    d.to_parquet(p)
    b = bars_4h(p)
    full = pd.read_parquet(raw / "AAAUSDT.parquet")
    assert b.index[0] == pd.Timestamp("2024-01-01 04:00")            # bar [00:00, 04:00) closes at 04:00
    assert b["close"].iloc[0] == pytest.approx(full["close"].iloc[3])  # the candle at 03:00 closes at 04:00
    assert b.index[-1] == pd.Timestamp("2024-01-01") + pd.Timedelta(hours=4 * ((len(full) - 2) // 4))
    assert len(b) == (len(full) - 2) // 4


def test_run_kind_reads_the_folder_name_and_refuses_unknown():
    assert [run_kind(n) for n in ("toklm_v3_seed0", "tokpanel_z_w32_seed0", "tokh5_z_w32_seed0",
                                  "tokrl_panelz_grpo_seed0")] == ["return", "z", "z5", "policy"]
    with pytest.raises(ValueError, match="unknown lab run"):
        run_kind("ridge_seed0")


def test_return_table_label_is_the_forward_close_ratio(prices):
    preds = _preds(prices, [pd.Timestamp("2024-02-01")])
    for hold in (1, 5):
        t = run_battery_table(preds, prices, "return", hold=hold)
        one = t[t["coin"] == "AAAUSDT"].reset_index(drop=True)
        c = prices[prices["coin"] == "AAAUSDT"].set_index("time")["close"]
        i = c.index.get_loc(one["end_time"].iloc[3])
        assert one["y_ret"].iloc[3] == pytest.approx(c.iloc[i + hold] / c.iloc[i] - 1.0)
        assert one["last_ret"].iloc[3] == pytest.approx(c.iloc[i] / c.iloc[i - 1] - 1.0)
        assert one["last_close"].iloc[3] == pytest.approx(c.iloc[i])
        assert (one["dir_true"] == np.sign(one["y_ret"])).all()
    t1, t5 = (run_battery_table(preds, prices, "return", hold=h) for h in (1, 5))
    row = preds.iloc[0]
    a, b = (x[(x["end_time"] == row["time"]) & (x["coin"] == row["coin"])].iloc[0] for x in (t1, t5))
    assert b["mu"] == pytest.approx(5 * a["mu"]) and b["sigma"] == pytest.approx(np.sqrt(5) * a["sigma"])


def test_p_dir_is_the_gaussian_probability_of_a_rise(prices):
    preds = _preds(prices, [pd.Timestamp("2024-02-01")])
    preds["mu"] = 0.0
    t = run_battery_table(preds, prices, "return")
    assert np.allclose(t["p_dir"], 0.5)
    preds["mu"], preds["sd"] = 0.01, 0.01
    assert np.allclose(run_battery_table(preds, prices, "return")["p_dir"], 0.8413447, atol=1e-6)


def test_relative_kinds_centre_the_label_by_timestamp_and_scale_causally(prices):
    preds = _preds(prices, [pd.Timestamp("2024-02-01")])
    for kind in ("z", "z5"):
        t = run_battery_table(preds, prices, kind)
        assert np.allclose(t.groupby("end_time")["y_ret"].mean(), 0.0, atol=1e-12)
        assert (t["sigma"] > 0).all()
    # the scale of a 'z' row at time t reads returns up to t only: changing a later price leaves it unchanged
    t0 = run_battery_table(preds, prices, "z")
    late = prices.copy()
    late.loc[late["time"] > pd.Timestamp("2024-02-05"), "close"] *= 1.5
    t1 = run_battery_table(preds, late, "z")
    early = t0["end_time"] < pd.Timestamp("2024-02-05")
    key = ["end_time", "coin"]
    m = t0[early].merge(t1[t1["end_time"] < pd.Timestamp("2024-02-05")], on=key, suffixes=("_a", "_b"))
    assert np.allclose(m["sigma_a"], m["sigma_b"]) and np.allclose(m["mu_a"], m["mu_b"])


def test_policy_run_scores_long_minus_short_in_vol_units(prices):
    t = prices[prices["time"] >= pd.Timestamp("2024-03-01")][["time", "coin"]].head(300).reset_index(drop=True)
    t["p_long"], t["p_short"], t["p_flat"], t["fold"] = 0.5, 0.2, 0.3, 0
    out = run_battery_table(t, prices, "policy")
    assert (out["mu"] > 0).all() and np.allclose(out["mu"], 0.3 * out["sigma"])
    assert np.allclose(out["p_dir"], 0.5 / 0.7)
    with pytest.raises(ValueError, match="p_long"):
        run_battery_table(t.drop(columns="p_long"), prices, "policy")


def test_a_row_without_a_candle_raises(prices):
    preds = _preds(prices, [pd.Timestamp("2024-02-01")])
    preds.loc[0, "time"] = pd.Timestamp("2020-01-01")
    with pytest.raises(ValueError, match="no candle"):
        run_battery_table(preds, prices, "return")


def test_load_run_and_split_folds(tmp_path, prices):
    preds = _preds(prices, [pd.Timestamp("2024-01-20") + pd.Timedelta(days=14 * i) for i in range(5)])
    for f, g in preds.groupby("fold"):
        d = tmp_path / "toklm_x" / f"fold_{f}"
        d.mkdir(parents=True)
        g.drop(columns="fold").to_parquet(d / "preds.parquet")
    loaded = load_run(tmp_path / "toklm_x")
    assert sorted(loaded["fold"].unique()) == [0, 1, 2, 3, 4]
    val, test = split_folds(run_battery_table(loaded, prices, "return"), n_val=3)
    assert val["end_time"].max() < test["end_time"].min()
    assert "fold" not in val.columns
    with pytest.raises(ValueError, match="cannot make a VAL"):
        split_folds(run_battery_table(loaded[loaded["fold"] < 3], prices, "return"), n_val=3)


def test_check_report_has_a_row_per_fold_the_controls_and_a_trust_line(prices):
    preds = _preds(prices, [pd.Timestamp("2024-01-20") + pd.Timedelta(days=14 * i) for i in range(3)])
    table = run_battery_table(preds, prices, "return")
    text = check_report(preds, table, name="toklm_x", kind="return")
    assert text.count("\n  ") >= 4 and "trust:" in text and "shuffled" in text and "uniform" in text
    assert "folds with IC > 0" in text
    no_lp = check_report(preds.drop(columns="lp"), table.drop(columns="fold").assign(fold=table["fold"]),
                         name="tokh5_x", kind="z5")
    assert "not saved" in no_lp


@pytest.mark.slow
def test_the_whole_battery_runs_on_an_adapter_table(prices):
    preds = _preds(prices, [pd.Timestamp("2024-01-20") + pd.Timedelta(days=14 * i) for i in range(5)])
    val, test = split_folds(run_battery_table(preds, prices, "return"), n_val=3)
    sections = full_battery(val, test, 0.0008, 1, trim="best", drop_flat=True, account_books=None)
    assert "verdict" in sections and "account" in sections
