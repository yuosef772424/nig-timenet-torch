"""Build reporter

PURPOSE: BuildReporter: one progress line per coin of the store build, a final summary, and build_log.json; plus the
    process helpers rss_mb() and malloc_trim() the streaming build uses to keep RAM flat.
TAGS: reporter, progress lines, build log, rss, malloc trim, summary, store build
PITFALLS: lines mirror data.fetch.fetch_all but status words are ok / empty / missing / error; coin() is thread safe and
    counts in completion order; rss_mb reads /proc (Linux) and falls back to the PEAK from resource elsewhere;
    malloc_trim is a no-op without glibc.
"""

import ctypes
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["BuildReporter", "rss_mb", "malloc_trim", "fmt_ms"]

STATUSES = ("ok", "empty", "missing", "error")


def rss_mb() -> float:
    """Resident memory of this process in MB (/proc/self/statm; else the peak from resource; else 0)."""
    try:
        import os
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # KB on Linux, bytes on macOS
        return peak / (1e6 if sys.platform == "darwin" else 1e3)
    except (ImportError, OSError):
        return 0.0


def malloc_trim() -> None:
    """Hand freed heap pages back to the OS (glibc); a no-op anywhere else."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def fmt_ms(ms: int | None) -> str:
    """UTC ``YYYY-MM-DD HH:MM`` of a ms timestamp ("-" for None)."""
    if ms is None:
        return "-"
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


class BuildReporter:
    """Progress of one build: ``coin(...)`` per finished coin, ``summary()`` at the end, ``write(path)`` the log."""

    def __init__(self, total: int, out=print):
        self.total, self.out = int(total), out
        self.records: dict[str, dict] = {}
        self.peak_rss = rss_mb()
        self._lock = threading.Lock()

    def coin(self, name: str, status: str, rows: int = 0, seconds: float = 0.0, first_ts: int | None = None,
             last_ts: int | None = None, message: str = "") -> str:
        """Record one finished coin and print its line (returned too)."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        rss = rss_mb()
        with self._lock:
            self.peak_rss = max(self.peak_rss, rss)
            self.records[name] = {"status": status, "rows": int(rows), "seconds": round(float(seconds), 3),
                                  "rss_mb": round(rss, 1), "message": message}
            tag = f"[{len(self.records)}/{self.total}]"
            if status == "ok":
                line = (f"{tag} ok {name}: {rows:,} rows ({fmt_ms(first_ts)} .. {fmt_ms(last_ts)} UTC) "
                        f"{seconds:.1f} s, RSS {rss:.0f} MB" + (f" ({message})" if message else ""))
            elif status == "error":
                line = f"{tag} !! {name}: error {message}"
            else:
                line = f"{tag} -- {name}: {status}" + (f" ({message})" if message else "")
            self.out(line)
        return line

    def note(self, text: str) -> None:
        self.out(text)

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for r in self.records.values() if r["status"] == s) for s in STATUSES}

    def summary(self, size_bytes: int = 0) -> str:
        c = self.counts()
        rows = sum(r["rows"] for r in self.records.values() if r["status"] == "ok")
        line = (f"done {c['ok']}, empty {c['empty']}, missing {c['missing']}, failed {c['error']}; "
                f"{rows:,} rows, peak RSS {self.peak_rss:.0f} MB, {size_bytes / 1e6:,.1f} MB on disk")
        self.out(line)
        failed = sorted(n for n, r in self.records.items() if r["status"] == "error")
        if failed:
            self.out("failed: " + json.dumps(failed))
        return line

    def write(self, path) -> None:
        Path(path).write_text(json.dumps(self.records, indent=1, sort_keys=True), encoding="utf-8")
