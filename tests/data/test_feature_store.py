"""data.feature_store: a dataset built from the stored raw frames equals the one built from the candles; the layout,
the sealed period and the settings check."""

import json

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.data.build import build_dataset
from nig_timenet_torch.data.feature_store import MANIFEST, OTHER, RAW_DIR, build_store, category_of, store_coins
from nig_timenet_torch.data.sources import make_loader
from nig_timenet_torch.data_io.lock import load_lock
from tests.data.helpers import COINS, tiny_settings

# builds a dataset twice and a store (about 10 s): CI's slow step (rule E3)
pytestmark = pytest.mark.slow

KEYS = ("last_candles", "base_params", "y_close_reg", "y_high_reg", "y_low_reg")


def _from_store(settings, root, **extra):
    return settings.updated({"source.kind": "store", "source.root": str(root), **extra})


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("store")
    build_store(tiny_settings(), root, ("1h", "4h"), workers=2)
    return root


@pytest.mark.parametrize("tf,win", [("1h", 16), ("4h", 8)])
def test_a_build_from_the_store_equals_the_build_from_the_candles(store, tf, win):
    s = tiny_settings(**{"windows.tf_order": (tf,), "windows.window_sizes": {tf: win}})
    a = build_dataset(s)
    b = build_dataset(_from_store(s, store))
    assert a["asset_bounds"] == b["asset_bounds"] and a["feature_order"] == b["feature_order"]
    for k in (f"X_{tf}", *KEYS):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_the_store_is_one_small_file_per_coin_by_time_frame_and_category(store):
    man = json.loads((store / MANIFEST).read_text())
    assert man["timeframes"] == ["1h", "4h"] and store_coins(store) == sorted(COINS)
    for name in COINS:
        assert category_of(name) == OTHER
        assert (store / RAW_DIR / OTHER / f"{name}.parquet").exists()
        for tf in ("1h", "4h"):
            df = pd.read_parquet(store / tf / OTHER / f"{name}.parquet")
            assert len(df) == man["frames"][tf]["coins"][name]["rows"]
            assert df["close"].dtype == np.float64 and df["RSI_14"].dtype == np.float32   # unscaled RSI in [0, 100]
            assert df["RSI_14"].between(0, 100).all() and df["RSI_14"].std() > 5
    assert category_of("BTCUSDT") == "Large_Caps"


def test_excluding_columns_is_allowed_but_other_feature_settings_are_refused(store):
    s = tiny_settings(**{"features.exclude_from_features": ("open", "high", "low", "RSI_14")})
    assert "RSI_14" not in build_dataset(_from_store(s, store))["feature_order"]
    other = tiny_settings(**{"features.indicator_settings": {"rsi": [7]}})
    with pytest.raises(ValueError, match="other feature settings"):
        build_dataset(_from_store(other, store))
    with pytest.raises(ValueError, match="no frames of"):
        build_dataset(_from_store(tiny_settings(**{"windows.tf_order": ("2h",),
                                                   "windows.window_sizes": {"2h": 8}}), store))


def test_nothing_at_or_after_the_time_seal_is_stored(tmp_path):
    seal = load_lock().time_seal
    s = tiny_settings()
    base = make_loader(s.source)

    def across_the_seal(name):                    # the same candles moved so that they end 5 days after the seal
        df = base(name)
        return df.set_axis(df.index + (seal + pd.Timedelta("5D") - df.index[-1]))

    man = build_store(s, tmp_path, ("1h",), loader=across_the_seal)
    for name in COINS:
        assert pd.Timestamp(man["raw"][name]["last"]) < seal
        assert pd.Timestamp(man["frames"]["1h"]["coins"][name]["last"]) < seal
