"""Streaming store build

PURPOSE: build_store(settings): per-coin streaming read (ThreadPool of `workers`), sort, de-duplicate, QC masks,
    resumable parts, then memmap concatenation into the store layout (docs/plans/2026-12-05-p2-store-spec.md).
TAGS: store build, streaming, resume, parts, memmap, workers, ram cap, sealed coins, qc report, manifest, P2
PITFALLS: RAM must not grow with the coin count: never hold two coins' worth per worker, never concatenate in memory;
    a coin is resumed only when its done.json matches the source fingerprint AND the base frame AND the QC specs;
    sealed coins are dropped before anything is read; the manifest is written LAST (its existence = a complete
    store); a failing coin is logged and skipped, it does not stop the rest.
"""

import hashlib
import json
import shutil
import time
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.components import fingerprint
from nig_timenet_torch.data.store.qc import QC_CHECKS
from nig_timenet_torch.data.store.qc import catalog as _qc_catalog  # noqa: F401  (registers the checks)
from nig_timenet_torch.data.store.reporter import BuildReporter, malloc_trim, rss_mb
from nig_timenet_torch.data.store.settings import StoreSettings
from nig_timenet_torch.data.store.sources import RAW_COLUMNS, REQUIRED_COLUMNS, SOURCES
from nig_timenet_torch.data.store.sources import catalog as _src_catalog  # noqa: F401  (registers sources)
from nig_timenet_torch.data_io.lock import is_sealed, load_lock

__all__ = ["build_store", "VERSION"]

VERSION = 1
_OPTIONAL = tuple(c for c in RAW_COLUMNS if c not in REQUIRED_COLUMNS)


def _normalise(cols: dict) -> tuple[dict, int]:
    """Typed, sorted, de-duplicated (the LAST row of a duplicate time wins) columns and the dropped-duplicate count."""
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"source returned no column(s) {missing}")
    n = len(cols["ts"])
    out = {}
    for c in RAW_COLUMNS:
        if c in cols:
            if len(cols[c]) != n:
                raise ValueError(f"column {c!r} has {len(cols[c])} rows, ts has {n}")
            out[c] = np.asarray(cols[c], dtype=np.int64 if c == "ts" else np.float64)
        else:
            out[c] = np.full(n, np.nan)
    order = np.argsort(out["ts"], kind="stable")
    keep = order[np.r_[out["ts"][order][1:] != out["ts"][order][:-1], True]] if n else order
    dropped = n - len(keep)
    if dropped or not np.array_equal(order, np.arange(n)):
        out = {c: v[keep] for c, v in out.items()}
    return out, dropped


def _last_real_ts(c: dict) -> int | None:
    """ts of the last bar with volume > 0 and (high > low or close != previous close); None if there is none."""
    n = len(c["ts"])
    if not n:
        return None
    moved = c["high"] > c["low"]
    moved[1:] |= c["close"][1:] != c["close"][:-1]
    real = np.nonzero((c["volume"] > 0) & moved)[0]
    return int(c["ts"][real[-1]]) if len(real) else None


def _gaps(ts: np.ndarray, base_ms: int) -> tuple[int, int]:
    """(number of holes between consecutive rows, the longest hole in missing bars)."""
    if len(ts) < 2:
        return 0, 0
    miss = np.diff(ts) // base_ms - 1
    return int((miss > 0).sum()), int(max(miss.max(), 0))


def _file_stat(params, name: str) -> list:
    """size + mtime of the coin's file when the source params look like a file source (root/raw_dir/pattern)."""
    root = getattr(params, "root", None)
    if root is None:
        return []
    pattern = getattr(params, "pattern", "{name}.csv.gz")
    base = Path(root) / getattr(params, "raw_dir", "")
    fname = pattern.format(name=name)
    alts = [fname, fname[:-3] if fname.endswith(".gz") else fname + ".gz"]
    for alt in alts:
        p = base / alt
        if p.is_file():
            st = p.stat()
            return [alt, st.st_size, st.st_mtime_ns]
    return []


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=repr).encode()).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def _read_coin(name: str, src_comp, src_params, qc_resolved, base_ms: int, parts: Path, coin_fp: str) -> dict:
    """Pass 1 of one coin: returns its record {status, rows, seconds, first_ts, last_ts, message, stats?}."""
    t0 = time.monotonic()
    pdir = parts / name
    done = pdir / "done.json"
    if done.is_file():
        d = json.loads(done.read_text(encoding="utf-8"))
        if d.get("fingerprint") == coin_fp:
            return {**d["meta"], "status": "ok", "seconds": time.monotonic() - t0, "message": "resumed"}
    try:
        raw = src_comp.fn(src_params, name)
    except FileNotFoundError as e:
        return {"status": "missing", "rows": 0, "seconds": time.monotonic() - t0, "message": str(e)}
    cols, dropped = _normalise(raw)
    rows = len(cols["ts"])
    if rows == 0:
        return {"status": "empty", "rows": 0, "seconds": time.monotonic() - t0, "message": ""}
    masks = {}
    for cname, (comp, params) in qc_resolved.items():
        m = np.asarray(comp.fn(cols, params, base_ms))
        if m.dtype != bool or m.shape != (rows,):
            raise ValueError(f"qc check {cname!r} returned {m.dtype} {m.shape}, expected bool ({rows},)")
        masks[cname] = m
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True)
    for c, v in cols.items():
        np.save(pdir / f"{c}.npy", v)
    for cname, m in masks.items():
        np.save(pdir / f"qc_{cname}.npy", m)
    gaps, max_gap = _gaps(cols["ts"], base_ms)
    meta = {"rows": rows, "first_ts": int(cols["ts"][0]), "last_ts": int(cols["ts"][-1]),
            "last_real_ts": _last_real_ts(cols),
            "stats": {"rows": rows, "duplicates_dropped": dropped,
                      "off_grid": int((cols["ts"] % base_ms != 0).sum()), "gaps": gaps, "max_gap_bars": max_gap,
                      "qc": {k: int(m.sum()) for k, m in masks.items()}}}
    del cols, masks
    _write_json(done, {"fingerprint": coin_fp, "meta": meta})   # LAST: its presence marks the part as complete
    return {**meta, "status": "ok", "seconds": time.monotonic() - t0, "message": ""}


def _pass1(names, workers: int, ram_cap_mb: int, job, reporter: BuildReporter) -> dict:
    """Run `job(name)` over `names`: at most `workers` in flight, wait for them all when RSS is above the cap."""
    results, inflight = {}, {}
    queue = list(names)

    def collect(done_set):
        for fut in done_set:
            name = inflight.pop(fut)
            try:
                rec = fut.result()
            except Exception as e:   # one coin must not stop the rest
                rec = {"status": "error", "rows": 0, "seconds": 0.0, "message": f"{type(e).__name__}: {e}"}
            malloc_trim()
            results[name] = rec
            reporter.coin(name, rec["status"], rec.get("rows", 0), rec.get("seconds", 0.0), rec.get("first_ts"),
                          rec.get("last_ts"), rec.get("message", ""))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while queue or inflight:
            over = ram_cap_mb > 0 and rss_mb() > ram_cap_mb
            if over and inflight:
                collect(wait(list(inflight), return_when=ALL_COMPLETED).done)
                continue
            if queue and len(inflight) < workers:
                name = queue.pop(0)
                inflight[pool.submit(job, name)] = name
                continue
            collect(wait(list(inflight), return_when=FIRST_COMPLETED).done)
    return results


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _pass2(out: Path, base_frame: str, good: list, results: dict, qc_names: list,
           reporter: BuildReporter) -> tuple[list, int]:
    """Concatenate the parts of the `good` coins into the store arrays (memmap, coin by coin); write coins.json and
    qc_report.json; the old manifest is removed first (a store without one is incomplete)."""
    parts = out / "parts"
    total = sum(results[n]["rows"] for n in good)
    base_dir = out / "raw" / base_frame
    qc_dir = out / "qc"
    est = total * 8 * (len(RAW_COLUMNS) + len(qc_names) / 8)
    free = shutil.disk_usage(out).free
    reporter.note(f"store size estimate {est / 1e6:,.1f} MB for {total:,} rows of {len(good)} coins "
                  f"(free disk {free / 1e6:,.1f} MB)")
    if free < est:
        raise OSError(f"not enough free disk for the store: need about {est / 1e6:,.1f} MB, "
                      f"{free / 1e6:,.1f} MB free at {out}")

    (out / "manifest.json").unlink(missing_ok=True)   # a store without a manifest is incomplete
    base_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    arrays = {c: np.lib.format.open_memmap(base_dir / f"{c}.npy", mode="w+",
                                           dtype=np.int64 if c == "ts" else np.float64, shape=(total,))
              for c in RAW_COLUMNS}
    masks = {n: np.lib.format.open_memmap(qc_dir / f"{n}.npy", mode="w+", dtype=bool, shape=(total,))
             for n in qc_names}
    coins, report, pos = [], {}, 0
    for name in good:
        r = results[name]
        end = pos + r["rows"]
        for c in RAW_COLUMNS:
            arrays[c][pos:end] = np.load(parts / name / f"{c}.npy", mmap_mode="r")
        for n in qc_names:
            masks[n][pos:end] = np.load(parts / name / f"qc_{n}.npy", mmap_mode="r")
        coins.append({"name": name, "start": pos, "end": end, "first_ts": r["first_ts"], "last_ts": r["last_ts"],
                      "rows": r["rows"], "last_real_ts": r["last_real_ts"]})
        report[name] = dict(r["stats"])
        pos = end
    for m in (*arrays.values(), *masks.values()):
        m.flush()
    del arrays, masks
    _write_json(out / "coins.json", coins)
    _write_json(out / "qc_report.json", report)
    return coins, total


def build_store(settings: StoreSettings, reporter: BuildReporter | None = None) -> dict:
    """Build the raw bar store at ``settings.out`` and return its manifest (see the spec's layout section)."""
    if not settings.out:
        raise ValueError("StoreSettings.out is empty: give the store folder")
    src_comp, src_params = SOURCES.resolve(settings.source)
    qc_specs = settings.qc or tuple({"name": n} for n in QC_CHECKS.names())   # empty = every registered check
    qc_resolved = {}
    for spec in qc_specs:
        comp, params = QC_CHECKS.resolve(spec)
        qc_resolved[comp.name] = (comp, params)
    base_ms = settings.base_ms
    lock = load_lock()
    seal = settings.time_seal or lock.time_seal.isoformat()
    names_all = settings.coin_names()
    if not names_all:
        raise ValueError("no coins: set StoreSettings.coins or coins_file")
    sealed = [n for n in names_all if is_sealed(n, lock)]
    names = [n for n in names_all if n not in set(sealed)]
    reporter = reporter or BuildReporter(len(names))
    if sealed:
        reporter.note(f"{len(sealed)} sealed coins dropped: {', '.join(sealed)}")

    out = Path(settings.out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    qc_fp = _digest({n: fingerprint(c, p) for n, (c, p) in qc_resolved.items()})
    src_fp = fingerprint(src_comp, src_params)
    fps = {n: _digest([src_fp, _file_stat(src_params, n), qc_fp, base_ms]) for n in names}

    def job(name):
        return _read_coin(name, src_comp, src_params, qc_resolved, base_ms, parts, fps[name])

    results = _pass1(names, settings.workers, settings.ram_cap_mb, job, reporter)
    reporter.write(out / "build_log.json")

    good = [n for n in names if results[n]["status"] == "ok"]
    if not good:
        reporter.summary()
        raise ValueError("no coin produced any row: nothing to store")
    coins, total = _pass2(out, settings.base_frame, good, results, list(qc_resolved), reporter)
    manifest = {"version": VERSION, "base_frame": settings.base_frame, "base_ms": base_ms,
                "columns": list(RAW_COLUMNS), "coins": len(coins), "rows": total, "source": dict(settings.source),
                "source_fingerprint": src_fp, "qc": {n: cfg.to_dict(p) for n, (_, p) in qc_resolved.items()},
                "time_seal": seal, "sealed_dropped": sealed,
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "max_ts": max(c["last_ts"] for c in coins)}
    if not settings.keep_parts:
        shutil.rmtree(parts)
    _write_json(out / "manifest.json", manifest)
    reporter.summary(_dir_size(out))
    return manifest
