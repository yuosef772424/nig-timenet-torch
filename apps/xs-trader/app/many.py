"""MANY, the one that chooses its side: sixteen small networks that share their matrices (TabM), read only the last day's 158
features (the coin's own, less the day's mean, that over the day's spread, and the mean) and vote. Arm ``manyabs`` of Round LOSS080
(``lab/arch/frozen_many_abs``), seeds 20 and 21 of fold 2026Q2, trained on days up to 2025-09-25: its label is the coin's own
five-day move, the day's mean left in, so the forecasts of a day say where it sees the market. A forecast above ``centre`` (the mean
forecast of the validation days) calls the coin up, and the share of coins called up is the share of a two-sided book that is bought.
NumPy alone; ``model/many.npz`` holds the weights (``docs/audit/2026-12-25-phone-many``)."""
from pathlib import Path

import numpy as np

from .engine import MODEL, Day, pct_rank
from .older import gelu

SEEDS = (20, 21)


def load(file: Path = MODEL / "many.npz") -> dict:
    z = np.load(file)
    return {"names": [str(n) for n in z["names"]], "med": z["med"], "mad": z["mad"], "centre": z["centre"],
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


def scores(day: Day, net: dict) -> tuple[np.ndarray, np.ndarray]:
    """By coin: the mean of the seeds' percentile ranks, and the share of the seeds that call it up; neither for a coin with too
    short a past for a volatility."""
    vol, out, up = day.spread[0][day.u], np.full(len(day.coins), np.nan), np.full(len(day.coins), np.nan)
    ok = np.isfinite(vol) & (vol > 0)
    x = np.nan_to_num(np.clip((day.features(0, net["names"])[ok] - net["med"]) / net["mad"], -3, 3))
    x = x.astype(np.float16).astype(np.float32)                    # as it was trained
    said = [forecast(x, w) for w in net["nets"]]
    out[day.u[ok]] = np.mean([pct_rank(y) for y in said], axis=0)
    up[day.u[ok]] = np.mean([y > c for y, c in zip(said, net["centre"], strict=True)], axis=0)
    return out, up
