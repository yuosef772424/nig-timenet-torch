"""Test-only store components (names start with t_): an in-memory source with call/in-flight counters and a QC check."""

import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from nig_timenet_torch.data.store.qc import QC_CHECKS
from nig_timenet_torch.data.store.sources import SOURCES

BASE_MS = 900_000
START = 1_700_000_100_000 - 1_700_000_100_000 % BASE_MS


class Probe:
    """Shared state of t_mem: which coins were read, how many ran at once, which coins fail."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.calls, self.inflight, self.peak, self.fail, self.delay = [], 0, 0, set(), 0.0


PROBE = Probe()


@dataclass(frozen=True)
class MemParams:
    root: str = ""
    raw_dir: str = ""
    pattern: str = "{name}.txt"
    n: int = 60
    messy: bool = True      # shuffle rows and repeat one bar (older copy first)


def make_bars(name: str, n: int, salt: str = "", messy: bool = True) -> dict:
    """Deterministic clean bars of a coin (sorted, unique), the truth a messy source is compared with."""
    rng = np.random.default_rng(zlib.crc32((name + salt).encode()))
    close = 100 + np.cumsum(rng.normal(size=n))
    open_ = np.r_[close[0], close[:-1]]
    return {"ts": START + np.arange(n, dtype=np.int64) * BASE_MS, "open": open_,
            "high": np.maximum(open_, close) + 0.5, "low": np.minimum(open_, close) - 0.5, "close": close,
            "volume": rng.uniform(1, 10, n)}


@SOURCES.register("t_mem", params=MemParams, description="test: deterministic in-memory coins")
def t_mem(params: MemParams, name: str) -> dict:
    with PROBE.lock:
        PROBE.calls.append(name)
        PROBE.inflight += 1
        PROBE.peak = max(PROBE.peak, PROBE.inflight)
    try:
        if PROBE.delay:
            time.sleep(PROBE.delay)
        if name in PROBE.fail:
            raise RuntimeError("boom")
        salt = ""
        if params.root:
            f = Path(params.root) / params.raw_dir / params.pattern.format(name=name)
            if not f.is_file():
                raise FileNotFoundError(str(f))
            salt = f.read_text()
        if name.startswith("EMPTY"):
            return {c: np.zeros(0) for c in ("ts", "open", "high", "low", "close", "volume")}
        bars = make_bars(name, params.n, salt)
        if params.messy:   # a wrong copy of bar 5 FIRST (the later, right copy must win), then shuffled rows
            wrong = {c: bars[c][[5]].copy() for c in bars}
            wrong["close"] = wrong["close"] + 1000.0
            both = {c: np.concatenate([wrong[c], bars[c]]) for c in bars}
            perm = np.r_[0, 1 + np.random.default_rng(1).permutation(params.n)]
            bars = {c: v[perm] for c, v in both.items()}
        return bars
    finally:
        with PROBE.lock:
            PROBE.inflight -= 1


@dataclass(frozen=True)
class FlatParams:
    min_run: int = 5


@QC_CHECKS.register("t_flat", params=FlatParams, description="test: bars whose close equals the previous close")
def t_flat(cols: dict, params: FlatParams, base_ms: int) -> np.ndarray:
    c = cols["close"]
    m = np.zeros(len(c), dtype=bool)
    m[1:] = c[1:] == c[:-1]
    return m


@pytest.fixture
def probe():
    PROBE.reset()
    yield PROBE
    PROBE.reset()
