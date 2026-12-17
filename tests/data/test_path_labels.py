"""Path labels (TargetSettings.path_bars = K): built by the pipeline, added to a built dataset without a rebuild, the
label end that purging reads, and no leakage past bar K (planted spikes). Off (K = 0) the dataset has no new key."""

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.core.label_time import PATH_KEY, label_bars
from nig_timenet_torch.data.build import build_dataset
from nig_timenet_torch.data.path_labels import add_path_labels, add_path_labels_artifact, close_at_offsets
from nig_timenet_torch.data.sources import synthetic_market
from nig_timenet_torch.data_io.artifact import load_artifact
from nig_timenet_torch.data_io.artifact_writer import restrict_to_time_seal, write_artifact
from nig_timenet_torch.data_io.lock import load_lock
from nig_timenet_torch.data_io.split_plan import check_split_purity, purge_embargo_split, sample_times
from tests.data.helpers import COINS, tiny_settings

K = 5
TS = 3          # last_candles column of the entry bar's open time (ns)
LAST_CLOSE = 2
HOUR = 3600 * 10**9


def _market():
    return synthetic_market(list(COINS), 40, 40)


def _build(market, **extra):
    s = tiny_settings(**{"windows.stride": 1, **extra})
    return build_dataset(s, loader=lambda n: market[n])


def _row(ds, coin, ts):
    b = next(b for b in ds["asset_bounds"] if b["name"] == coin)
    hit = np.flatnonzero(ds["last_candles"][b["start"]:b["end"], TS] == ts)
    return b["start"] + int(hit[0])


def _spike(market, coin, ts_ns, factor=1.5):
    """A copy of ``market`` whose bar OPENING at ts_ns of ``coin`` has its close (and high) multiplied."""
    out = dict(market)
    df = market[coin].copy()
    t = pd.Timestamp(ts_ns, tz=df.index.tz)
    df.loc[t, "close"] *= factor
    df.loc[t, "high"] = max(df.loc[t, "high"], df.loc[t, "close"])
    out[coin] = df
    return out


def test_off_adds_no_key_and_the_default_is_zero():
    ds = _build(_market())
    assert PATH_KEY not in ds and "path_bars" not in ds
    assert tiny_settings().targets.path_bars == 0


def test_the_pipeline_builds_plain_returns_of_the_next_k_closes():
    market = _market()
    ds = _build(market, **{"targets.path_bars": K})
    pc = ds[PATH_KEY]
    assert pc.shape == (len(ds["last_candles"]), K) and pc.dtype == np.float32 and ds["path_bars"] == K
    assert np.isfinite(pc).all()
    i = len(ds["last_candles"]) // 2
    b = next(b for b in ds["asset_bounds"] if b["start"] <= i < b["end"])
    close = market[b["name"]]["close"]
    ts = pd.Timestamp(int(ds["last_candles"][i, TS]), tz=close.index.tz)
    pos = close.index.get_loc(ts)
    want = close.to_numpy()[pos + 1:pos + 1 + K] / close.to_numpy()[pos] - 1
    np.testing.assert_allclose(pc[i], want, rtol=2e-6)
    assert ds["last_candles"][i, LAST_CLOSE] == close.to_numpy()[pos]


def test_k_bars_are_required_so_the_tail_rows_are_dropped():
    market = _market()
    base = _build(market)
    withp = _build(market, **{"targets.path_bars": K})
    for a, b in zip(base["asset_bounds"], withp["asset_bounds"], strict=True):
        assert (a["end"] - a["start"]) - (b["end"] - b["start"]) == K - 1      # horizon 1 -> K = 5 loses 4 rows
    for coin in COINS:                      # the rows kept carry the same labels and features as without path labels
        ts = withp["last_candles"][withp["asset_bounds"][COINS.index(coin)]["start"], TS]
        i0, i1 = _row(base, coin, ts), _row(withp, coin, ts)
        for k in ("y_close_reg", "y_close_class", "X_1h"):
            np.testing.assert_array_equal(base[k][i0], withp[k][i1])


def test_a_spike_after_bar_k_changes_no_label_and_a_spike_on_bar_k_only_the_last_column():
    market = _market()
    ds = _build(market, **{"targets.path_bars": K})
    coin = COINS[2]
    b = next(b for b in ds["asset_bounds"] if b["name"] == coin)
    i = (b["start"] + b["end"]) // 2
    ts = int(ds["last_candles"][i, TS])
    y_keys = [k for k in ds if k.startswith("y_")]
    late = _build(_spike(market, coin, ts + (K + 1) * HOUR), **{"targets.path_bars": K})   # bar K + 1: no change
    j = _row(late, coin, ts)
    np.testing.assert_array_equal(late[PATH_KEY][j], ds[PATH_KEY][i])
    for k in y_keys:
        np.testing.assert_array_equal(late[k][j], ds[k][i])
    np.testing.assert_array_equal(late["last_candles"][j, :5], ds["last_candles"][i, :5])
    on = _build(_spike(market, coin, ts + K * HOUR), **{"targets.path_bars": K})            # bar K: last column only
    j = _row(on, coin, ts)
    np.testing.assert_array_equal(on[PATH_KEY][j, :K - 1], ds[PATH_KEY][i, :K - 1])
    assert on[PATH_KEY][j, K - 1] != ds[PATH_KEY][i, K - 1]
    for k in y_keys:
        np.testing.assert_array_equal(on[k][j], ds[k][i])


@pytest.mark.parametrize("horizon", [1, 2])
def test_add_path_labels_equals_the_pipeline_build_without_a_rebuild(horizon):
    market = _market()
    plain = _build(market, **{"targets.horizon": horizon})
    built = _build(market, **{"targets.horizon": horizon, "targets.path_bars": K})
    added, report = add_path_labels(plain, K)
    assert added["path_bars"] == K and added["data_settings"]["targets"]["path_bars"] == K
    assert report["rows_before"] == len(plain["last_candles"]) and report["rows_after"] == len(added["last_candles"])
    assert [(b["name"], b["end"] - b["start"]) for b in added["asset_bounds"]] == [
        (b["name"], b["end"] - b["start"]) for b in built["asset_bounds"]]
    np.testing.assert_array_equal(added["last_candles"], built["last_candles"])
    np.testing.assert_allclose(added[PATH_KEY], built[PATH_KEY], rtol=2e-6)
    for k in ("y_close_reg", "X_1h", "base_params"):
        np.testing.assert_array_equal(added[k], built[k])
    assert label_bars(added) == max(horizon, K)
    assert PATH_KEY not in plain                                       # the input dataset is not touched


def test_add_path_labels_refuses_what_it_cannot_do():
    market = _market()
    sparse = build_dataset(tiny_settings(), loader=lambda n: market[n])          # stride 8: bars 1..K are not rows
    with pytest.raises(ValueError, match="rebuild the artifact"):
        add_path_labels(sparse, K)
    ds, _ = add_path_labels(_build(market), K)
    with pytest.raises(ValueError, match="already has"):
        add_path_labels(ds, K)
    with pytest.raises(ValueError, match="k must be"):
        add_path_labels(_build(market), 0)
    with pytest.raises(ValueError, match="path_bars must be"):
        tiny_settings(**{"targets.path_bars": -1})


def test_close_at_offsets_reads_last_and_future_closes_by_exact_time():
    ts = np.array([0, 1, 2, 4]) * HOUR                     # a hole at bar 3
    last = np.array([10., 11., 12., 14.])
    fut = np.array([12., 13., 14., 16.])                    # horizon 2: row t holds the close of bar t + 2
    got = close_at_offsets(ts, last, fut, 2, HOUR, 3)
    assert got[0].tolist() == [11., 12., 13.]              # bars 1, 2 from rows, bar 3 from row 1's future close
    assert got[1, :2].tolist() == [12., 13.] and got[1, 2] == 14.
    assert np.isnan(got[3, [0, 2]]).all() and got[3, 1] == 16.          # only the own future close is known


def _times_dataset(path_bars, n=40):
    last = np.zeros((n, 7))
    last[:, TS] = np.arange(n, dtype="int64") * HOUR
    ds = {"last_candles": last, "base_tf": "1h", "timeframes": ["1h"], "window_sizes": {"1h": 4},
          "forecast_horizon": 1}
    if path_bars:
        ds["path_bars"] = path_bars
    return ds


def test_the_label_end_is_the_later_of_the_horizon_and_the_path():
    _, fe, le0 = sample_times(_times_dataset(0))
    _, _, le5 = sample_times(_times_dataset(K))
    np.testing.assert_array_equal(le0, fe + 1 * HOUR)                  # ts + (h + 1) bars
    np.testing.assert_array_equal(le5, fe + K * HOUR)                  # ts + (K + 1) bars
    _, _, le1 = sample_times(_times_dataset(1))
    np.testing.assert_array_equal(le1, le0)                            # a path no longer than the horizon: same


def test_purge_uses_the_later_label_end_a_train_row_reaching_into_val_is_purged():
    cut = pd.Timestamp(20 * HOUR)
    plans = {}
    for pb in (0, K):
        fs, fe, le = sample_times(_times_dataset(pb))
        plans[pb] = purge_embargo_split(le, fs, cut, cut, pd.Timestamp(30 * HOUR), pd.Timestamp(30 * HOUR),
                                        pd.Timedelta(0), feature_end=fe)
        check_split_purity(plans[pb])
    only_without = np.setdiff1d(plans[0].train_idx, plans[K].train_idx)
    assert len(only_without) == K - 1                                  # rows whose path ends after the cut
    assert not np.isin(only_without, plans[K].val_idx).any()           # purged, not moved into val
    assert (np.asarray(plans[K].label_end)[plans[K].train_idx] <= int(cut.value)).all()


def test_the_time_seal_drops_rows_whose_path_reaches_it():
    lock = load_lock()
    n = 12
    ts = int(lock.time_seal.value) - (n + 1) * HOUR + np.arange(n, dtype="int64") * HOUR
    last = np.zeros((n, 7))
    last[:, TS] = ts
    ds = {"last_candles": last, "base_tf": "1h", "forecast_horizon": 1,
          "asset_bounds": [{"name": "C0USDT", "start": 0, "end": n}]}
    with_path = {**ds, "path_bars": K, PATH_KEY: np.zeros((n, K), "float32")}
    kept_h = len(restrict_to_time_seal(ds, lock)["last_candles"])
    out = restrict_to_time_seal(with_path, lock)
    assert kept_h - len(out["last_candles"]) == K - 1 and len(out["last_candles"]) > 0
    assert out[PATH_KEY].shape == (len(out["last_candles"]), K)


def test_an_artifact_on_disk_gets_path_labels_without_a_rebuild_and_loads_again(tmp_path):
    market = _market()
    plain = _build(market)
    write_artifact(plain, tmp_path / "src", source_commit="a" * 40)
    rec = add_path_labels_artifact(tmp_path / "src", tmp_path / "dst", K)
    assert rec["path_bars"] == K and rec["rows_after"] < rec["rows_before"]
    assert (tmp_path / "dst" / "path_labels.json").is_file()
    art = load_artifact(tmp_path / "dst")
    built = _build(market, **{"targets.path_bars": K})
    np.testing.assert_allclose(art.dataset[PATH_KEY], built[PATH_KEY], rtol=2e-6)
    assert art.dataset["path_bars"] == K and len(art.dataset["last_candles"]) == len(built["last_candles"])


def test_extreme_labels_hold_each_bars_high_and_low_against_the_entry():
    from nig_timenet_torch.core.schema import LAST_COLUMN_INDEX
    from nig_timenet_torch.data.path_labels import add_extreme_labels
    ds, _ = add_path_labels(_build(_market()), K)
    ex = add_extreme_labels(ds)
    last = np.asarray(ex["last_candles"])
    entry = last[:, LAST_COLUMN_INDEX["last_close"]]
    np.testing.assert_allclose(ex["path_high"][:, 0], last[:, LAST_COLUMN_INDEX["future_high_max"]] / entry - 1,
                               rtol=2e-6)
    np.testing.assert_allclose(ex["path_low"][:, 0], last[:, LAST_COLUMN_INDEX["future_low_min"]] / entry - 1,
                               rtol=2e-6)
    assert ex["path_high_filled"] < 0.01 * ex["path_high"].size        # a few bars no row knows take their close
    assert (ex["path_high"] >= ex[PATH_KEY] - 1e-6).all() and (ex["path_low"] <= ex[PATH_KEY] + 1e-6).all()
    assert ex["path_high"].shape == ex[PATH_KEY].shape and "path_high" not in ds
    with pytest.raises(ValueError, match="path labels first"):
        add_extreme_labels(_build(_market()))
    h2, _ = add_path_labels(_build(_market(), **{"targets.horizon": 2}), K)
    with pytest.raises(ValueError, match="horizon 1"):
        add_extreme_labels(h2)


def test_trailing_vol_is_known_at_the_entry_and_matches_the_coins_returns():
    from nig_timenet_torch.core.schema import LAST_COLUMN_INDEX
    from nig_timenet_torch.data.path_labels import add_trailing_vol
    ds, _ = add_path_labels(_build(_market()), K)
    tv = add_trailing_vol(ds, 6)["trail_vol"]
    assert tv.shape == (len(ds["last_candles"]),) and np.isfinite(tv).all() and (tv >= 0).all()
    b = ds["asset_bounds"][0]
    last = np.asarray(ds["last_candles"])[b["start"]:b["end"]]
    c = last[:, LAST_COLUMN_INDEX["last_close"]]
    i = 20                                        # rows of one coin at stride 1: the last 7 closes give 6 returns
    np.testing.assert_allclose(tv[b["start"] + i], np.std(np.diff(np.log(c[i - 6:i + 1]))), rtol=1e-4)
