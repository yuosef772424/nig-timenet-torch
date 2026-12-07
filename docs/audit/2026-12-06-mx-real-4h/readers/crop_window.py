"""H25s (round 8): the same contract artifact with only the last K bars of its window, as if it had been built with a
K-bar window. The rows, labels, coins and path labels stay the same.

Of the 18 channels of preprocessing_output_1, only two are scaled by the window itself (data/scaling.py):
- close: price_level, (close - median) / IQR of the window;
- volume: log_volume, robust-standardised log1p(volume) of the window.
Both are affine maps of the raw values within a window, and median and IQR commute with an affine map of positive scale.
So re-robust-scaling the stored values over the last K bars gives exactly the values a K-bar build would give, except
for the scale floors (|median| x 1e-3, 1e-8), which bind on almost no window. The other 16 channels are per-bar maps,
not window-dependent, and are only cut. base_params (the window's close median / IQR) is moved to the K-bar window.

    python crop_window.py SRC DST --bars 16
"""

import argparse
import time

import numpy as np

from nig_timenet_torch.data.derive import load_source, write_derived
from nig_timenet_torch.data.scaling import classify_feature

WINDOW_KINDS = {"price_level", "log_volume"}


def robust(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(median, IQR) over axis 1 of (n, T) values, the IQR floored at 1e-8 as data/scaling._standardize does."""
    q25, q50, q75 = np.percentile(x, [25, 50, 75], axis=1)
    return q50, np.maximum(q75 - q25, 1e-8)


def crop(ds: dict, bars: int) -> tuple[dict, dict]:
    (tf,) = ds["timeframes"]
    key = f"X_{tf}"
    x = np.asarray(ds[key])
    if not 1 < bars < x.shape[1]:
        raise ValueError(f"--bars must be in 2..{x.shape[1] - 1}, got {bars}")
    out = np.array(x[:, -bars:, :], dtype="float32")
    names = list(ds["feature_order"])
    rescaled = [n for n in names if classify_feature(n) in WINDOW_KINDS]
    bases = np.array(ds["base_params"], dtype="float32")
    for n in rescaled:
        j = names.index(n)
        col = out[:, :, j].astype("float64")
        med, iqr = robust(col)
        out[:, :, j] = ((col - med[:, None]) / iqr[:, None]).astype("float32")
        if classify_feature(n) == "price_level":
            bases = np.stack([bases[:, 0] + bases[:, 1] * med, bases[:, 1] * iqr], axis=1).astype("float32")
    new = {**ds, key: out, "base_params": bases, "window_sizes": {**dict(ds["window_sizes"]), tf: bars}}
    return new, {"rescaled": rescaled, "cut": [n for n in names if n not in rescaled]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--bars", type=int, default=16)
    a = ap.parse_args()
    t0 = time.monotonic()
    man, ds = load_source(a.src)
    new, rep = crop(ds, a.bars)
    rec = write_derived(a.src, a.dst, man, new, derivation_json="crop_window.json",
                        producer=f"readers/crop_window.py (last {a.bars} bars of {man.data_fingerprint})",
                        record={"bars": a.bars, **rep, "seconds": time.monotonic() - t0})
    print({k: rec[k] for k in ("fingerprint", "bars", "rescaled")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
