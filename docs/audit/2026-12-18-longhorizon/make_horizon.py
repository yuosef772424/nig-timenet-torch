"""LONGHORIZON: derive a K-bar-label artifact from a 1-bar one (no rebuild). Usage: python make_horizon.py SRC DST K
Uses data.path_labels (path_close / path_high / path_low of the K bars after each entry; rows whose K bars are not all
known are dropped, path_bars = K is stamped so every label end, and so the purge, is ts + K + 1 bars), then rewrites
the label columns of last_candles to the K-bar horizon: future_close = the close of bar K, future_high_max /
future_low_min = the highest high / lowest low over bars 1..K, forecast_horizon = K, and the stored y_*_reg / _class
re-encoded with the artifact's codec (so they decode to the new future prices). Every target the run builds
(split.target_mode relative re-derives the labels from last_candles) is then the K-bar move."""

import sys

import numpy as np

from nig_timenet_torch.core.schema import LAST_COLUMN_INDEX
from nig_timenet_torch.data.derive import load_source, write_derived
from nig_timenet_torch.data.path_labels import add_extreme_labels, add_path_labels
from nig_timenet_torch.data_io.target_codec import TARGET_CODECS, own_anchor_and_future
from nig_timenet_torch.workflow.run_common import codec_state

C = LAST_COLUMN_INDEX


def main() -> None:
    src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    man, ds = load_source(src)
    if int(ds["forecast_horizon"]) != 1:
        raise ValueError("make_horizon needs a 1-bar source artifact")
    new, report = add_path_labels(ds, k)
    new = add_extreme_labels(new)
    last = np.array(new["last_candles"], dtype=np.float64, copy=True)
    entry = last[:, C["last_close"]]
    last[:, C["future_close"]] = entry * (1.0 + np.asarray(new["path_close"], np.float64)[:, k - 1])
    last[:, C["future_high_max"]] = entry * (1.0 + np.asarray(new["path_high"], np.float64).max(axis=1))
    last[:, C["future_low_min"]] = entry * (1.0 + np.asarray(new["path_low"], np.float64).min(axis=1))
    new["last_candles"] = last.astype(np.asarray(ds["last_candles"]).dtype)
    new["forecast_horizon"] = k
    # the stored labels in the artifact's own codec (check_decode, rule B3: they must decode to the new future prices)
    state = codec_state(new)
    codec = TARGET_CODECS[state["mode"]]()
    for t in ("close", "high", "low"):
        reg = codec.encode(own_anchor_and_future(new["last_candles"], t), state)
        new[f"y_{t}_reg"] = reg.astype(np.asarray(ds[f"y_{t}_reg"]).dtype)
        new[f"y_{t}_class"] = (reg > 0).astype(np.asarray(ds[f"y_{t}_class"]).dtype)
    if isinstance(new.get("data_settings"), dict):
        new["data_settings"] = {**new["data_settings"], "longhorizon_k": k}
    rec = write_derived(src, dst, man, new, producer=f"docs/audit/2026-12-18-longhorizon/make_horizon.py K={k}",
                        derivation_json="longhorizon.json",
                        record={"k": k, **{key: report[key] for key in ("rows_before", "rows_after")}})
    print(rec)


if __name__ == "__main__":
    main()
