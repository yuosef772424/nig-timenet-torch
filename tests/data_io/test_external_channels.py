"""data/external_channels.py (round X1, 2026-12-08): a bar takes only records known at its close (funding settled
at or before it, metrics stamped a lag before it and not stale), the funding rate is put on 8 h, a bar without
metrics is zeros with ext_ok 0, and the derived artifact keeps the source's rows and adds three channels."""

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data import external_channels as xc
from nig_timenet_torch.data_io.artifact import load_artifact
from nig_timenet_torch.data_io.artifact_writer import write_artifact
from nig_timenet_torch.data_io.synthetic_panel import PanelSyntheticSettings, build_panel_synthetic

H = pd.Timedelta("1h").value


def _funding(times, rates, hours=8):
    return pd.DataFrame({"calc_time": [pd.Timestamp(t, tz="UTC").value // 1_000_000 for t in times],
                         "funding_interval_hours": hours, "last_funding_rate": rates})


def _metrics(start, n, ratio):
    t = pd.date_range(start, periods=n, freq="5min")
    return pd.DataFrame({"create_time": t.strftime("%Y-%m-%d %H:%M:%S"),
                         "sum_toptrader_long_short_ratio": ratio(np.arange(n))})


def _end(t):
    """The window's last bar OPENS at t (closes 4 h later)."""
    return np.array([pd.Timestamp(t, tz="UTC").value], dtype=np.int64)


def test_funding_is_the_last_settled_rate_at_the_bar_close_on_8h():
    f = _funding(["2023-01-01 00:00", "2023-01-01 08:00", "2023-01-01 12:00"], [0.0001, 0.0002, 0.0009])
    fund, _ = xc.coin_series(f, None)
    w = xc.external_windows(fund, None, _end("2023-01-01 04:00"), "4h", 2)   # bars close 04:00 and 08:00
    np.testing.assert_allclose(w[0, :, 0], [0.1, 0.2])                       # 1 bp, then 2 bp (settled at 08:00)
    assert not w[0, :, 1:].any()                                             # no metrics: top_ls 0, ext_ok 0
    fund4, _ = xc.coin_series(_funding(["2023-01-01 00:00"], [0.0001], hours=4), None)
    assert xc.external_windows(fund4, None, _end("2023-01-01 00:00"), "4h", 1)[0, 0, 0] == np.float32(0.2)


def test_top_ls_uses_only_records_a_lag_before_the_close_and_not_stale():
    m = _metrics("2023-01-01 00:00", 12 * 24, lambda i: np.exp(i / 1000.0))   # 24 h of 5-minute records
    _, top = xc.coin_series(None, m)
    w = xc.external_windows(None, top, _end("2023-01-01 08:00"), "4h", 1)    # closes 12:00
    i = (12 * 12) - 1                                                        # the record stamped 11:55
    np.testing.assert_allclose(w[0, 0, 1], i / 1000.0, rtol=1e-5)
    assert w[0, 0, 2] == 1.0
    late = xc.external_windows(None, top, _end("2023-01-02 08:00"), "4h", 1)  # 12 h after the last record: stale
    assert late[0, 0].tolist() == [0.0, 0.0, 0.0]


def test_no_lookahead_later_records_never_change_a_window():
    m = _metrics("2023-01-01 00:00", 12 * 24, lambda i: 1.0 + 0.001 * i)
    f = _funding(["2023-01-01 00:00", "2023-01-01 08:00", "2023-01-01 16:00"], [1e-4, 2e-4, 3e-4])
    a = xc.external_windows(*xc.coin_series(f, m), _end("2023-01-01 08:00"), "4h", 3)
    m2, f2 = m.copy(), f.copy()
    late = pd.to_datetime(m2["create_time"]) > pd.Timestamp("2023-01-01 11:55")
    m2.loc[late, "sum_toptrader_long_short_ratio"] = 5.0
    f2.loc[2, "last_funding_rate"] = -0.01
    b = xc.external_windows(*xc.coin_series(f2, m2), _end("2023-01-01 08:00"), "4h", 3)
    np.testing.assert_array_equal(a, b)


def test_derived_artifact_keeps_rows_and_adds_three_channels(tmp_path):
    src = tmp_path / "e4.dataset"
    write_artifact(build_panel_synthetic(PanelSyntheticSettings(n_coins=3, n_bars=200)), src, source_commit="0" * 40)
    a = load_artifact(src).dataset
    ts = np.asarray(a["last_candles"])[:, TS_COL].astype(np.int64)
    ext = tmp_path / "ext"
    ext.mkdir()
    first = a["asset_bounds"][0]["name"]
    t0 = pd.Timestamp(int(ts.min()), tz="UTC").tz_localize(None) - pd.Timedelta("10D")
    _funding([t0 + pd.Timedelta(hours=8 * k) for k in range(300)], [1e-4] * 300).to_parquet(
        ext / f"funding_{first}.parquet")
    _metrics(t0, 12 * 24 * 60, lambda i: np.full(len(i), 2.0)).to_parquet(ext / f"metrics_{first}.parquet")
    rec = xc.add_external_channels(src, tmp_path / "e4_x.dataset", ext)
    b = load_artifact(tmp_path / "e4_x.dataset").dataset
    n_old = len(a["feature_order"])
    assert list(b["feature_order"]) == [*a["feature_order"], *xc.CHANNELS]
    np.testing.assert_array_equal(np.asarray(b["X_4h"])[..., :n_old], np.asarray(a["X_4h"]))
    np.testing.assert_array_equal(np.asarray(a["last_candles"]), np.asarray(b["last_candles"]))
    new = np.asarray(b["X_4h"])[..., n_old:]
    s, e = a["asset_bounds"][0]["start"], a["asset_bounds"][0]["end"]
    assert np.allclose(new[s:e, :, 0], 0.1) and np.allclose(new[s:e, :, 1], np.log(2.0), atol=1e-6)
    assert (new[s:e, :, 2] == 1).all() and not new[e:].any()                 # other coins: no files, zeros
    assert rec["per_coin"][first]["metrics_file"] and 0 < rec["last_bar_top_known_share"] < 1
