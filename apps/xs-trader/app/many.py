"""MANY: sixteen small networks that share their matrices (TabM), read only the last day's 158 features (the coin's own, less the
day's mean, that over the day's spread, and the mean) and vote. Seeds 20 to 23 of the arm ``many`` of ``lab/arch``, trained on days
up to 2025-09-25 (``docs/audit/2026-12-24-pick/readers/many_train.py``). NumPy alone; ``model/many.npz`` holds the weights."""
from pathlib import Path

import numpy as np

from .engine import MODEL, Day, pct_rank
from .older import gelu

SEEDS = (20, 21, 22, 23)


def load(file: Path = MODEL / "many.npz") -> dict:
    z = np.load(file)
    return {"names": [str(n) for n in z["names"]], "med": z["med"], "mad": z["mad"],
            "nets": [{n.split("/", 1)[1]: z[n] for n in z.files if n.startswith(f"s{k}/")} for k in SEEDS]}


def forecast(x: np.ndarray, w: dict) -> np.ndarray:
    """``x``: all coins of one day x 158 scaled features -> one score a coin, the mean of the sixteen."""
    mid = np.broadcast_to(x.mean(0), x.shape)
    dev = x - mid
    x = np.concatenate([x, dev, dev / np.sqrt((dev * dev).mean(0) + 1e-6), mid], 1)
    k, width = w["s1"].shape
    first = (w["r"][:, None] * w["l1.weight"]).reshape(k * width, -1)
    h = gelu(((x @ first.T).reshape(-1, k, width) + w["l1.bias"]) * w["s1"])
    h = h + gelu((h @ w["l2.weight"].T + w["l2.bias"]) * w["s2"])
    return ((h * w["fc"]).sum(-1) + w["bias"]).mean(1)


def scores(day: Day, net: dict) -> np.ndarray:
    """The mean of the four seeds' percentile ranks; no score for a coin with too short a past for a volatility."""
    vol, out = day.spread[0][day.u], np.full(len(day.coins), np.nan)
    ok = np.isfinite(vol) & (vol > 0)
    x = np.nan_to_num(np.clip((day.features(0, net["names"])[ok] - net["med"]) / net["mad"], -3, 3))
    x = x.astype(np.float16).astype(np.float32)                    # as it was trained
    out[day.u[ok]] = np.mean([pct_rank(forecast(x, w)) for w in net["nets"]], axis=0)
    return out
