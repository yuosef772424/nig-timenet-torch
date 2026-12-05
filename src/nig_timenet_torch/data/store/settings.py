"""Store settings

PURPOSE: StoreSettings, the strict frozen settings of the raw bar store build (source, coins, output folder, base
    frame, workers, RAM cap, QC checks, resume), plus the coins-file reader and the base-frame parser.
TAGS: store settings, frozen dataclass, base frame, workers, ram cap, qc specs, coins file, time seal
PITFALLS: `qc` empty means EVERY check registered by the qc catalog with default params (not "no checks"); `time_seal`
    empty means the packaged holdout lock's seal; `coins` and `coins_file` are exclusive; `source` is a component spec
    {"name", "params"} resolved through SOURCES at build time, not here.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nig_timenet_torch.core import config as cfg

__all__ = ["StoreSettings", "base_ms_of", "read_coins_file"]

_UNIT_MS = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}


def base_ms_of(frame: str) -> int:
    """Bar length in ms of a frame name such as ``15m``, ``1h``, ``1d`` (``1D`` accepted); anything else raises."""
    m = re.fullmatch(r"(\d+)([mhdMHD])", str(frame).strip())
    if not m or int(m.group(1)) <= 0:
        raise ValueError(f"base_frame: expected a frame like '15m', '1h' or '1d', got {frame!r}")
    return int(m.group(1)) * _UNIT_MS[m.group(2).lower()]


def read_coins_file(path: str) -> list[str]:
    """Symbols of a text file, one per line; blank lines and ``#`` comments (whole-line or trailing) are ignored."""
    lines = (ln.split("#", 1)[0].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines())
    return [ln for ln in lines if ln]


def _tuple(value: Any) -> Any:
    return tuple(_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value


@dataclass(frozen=True)
class StoreSettings:
    """What ``build_store`` builds and from where."""
    source: dict = field(default_factory=lambda: {"name": "csv_files"})   # SOURCES spec {"name", "params"}
    coins: tuple = ()                 # explicit coin names (exclusive with coins_file)
    coins_file: str = ""              # text file, one symbol per line, replaces `coins`
    out: str = ""                     # the store folder (required)
    base_frame: str = "15m"           # the frame stored as downloaded; larger frames come from the converter
    workers: int = 4                  # coins read in parallel (at most this many in flight)
    ram_cap_mb: int = 0               # 0 = no cap; above it the build waits for running coins before submitting more
    qc: tuple = ()                    # QC specs {"name", "params"}; EMPTY = every check of the qc catalog, defaults
    keep_parts: bool = True           # keep parts/<coin>/ (the resume unit) after a successful build
    time_seal: str = ""               # ISO time of the holdout time seal; "" = the packaged lock's

    def __post_init__(self):
        object.__setattr__(self, "coins", tuple(str(c) for c in _tuple(self.coins)))
        object.__setattr__(self, "qc", tuple(self.qc))
        if self.coins and self.coins_file:
            raise ValueError("StoreSettings: give coins or coins_file, not both")
        if self.workers < 1:
            raise ValueError(f"StoreSettings.workers must be >= 1, got {self.workers}")
        if self.ram_cap_mb < 0:
            raise ValueError(f"StoreSettings.ram_cap_mb must be >= 0, got {self.ram_cap_mb}")
        base_ms_of(self.base_frame)

    @property
    def base_ms(self) -> int:
        return base_ms_of(self.base_frame)

    def coin_names(self) -> tuple[str, ...]:
        """The coins to build, in order, duplicates dropped (from the coins file when one is set)."""
        names = read_coins_file(self.coins_file) if self.coins_file else self.coins
        return tuple(dict.fromkeys(names))

    @classmethod
    def from_dict(cls, d: dict, *, strict: bool = True) -> "StoreSettings":
        return cfg.from_dict(cls, d, strict=strict)

    def to_dict(self) -> dict:
        return cfg.to_dict(self)

    def updated(self, patch: dict | None = None, /, **changes) -> "StoreSettings":
        """A copy with `patch` applied (``s.updated({"workers": 2})``)."""
        return cfg.updated(self, patch, **changes)
