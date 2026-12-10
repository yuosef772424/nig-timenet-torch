"""Raw feature store

PURPOSE: Compute every coin's feature frames ONCE (indicators, custom and cross-asset columns, NOT scaled, no windows,
    no labels) for several time frames, store them as small parquet files by time frame / coin category / coin, and
    read them back so a dataset build only cuts windows, scales and labels (source kind "store").
TAGS: feature store, raw features, unscaled, parquet, categories, 1h 4h 1d, manifest, source kind store, fast build
PITFALLS: a build from a store must use the store's feature settings (checked; exclude_from_features may differ);
    cross-asset columns (breadth, orth) see the store's universe, not the coins of the build; bars at or after the
    lock's time seal are never stored; with several time frames each comes from its own stored frame (the higher one
    is cut to complete bars in "closed" mode), which matches a raw build exactly only for a single time frame.

Owner (2026-12-10): "build the data as is, without normalisation, and make the code work on ready features so that
only the split, the normalisation and the target are done". Layout of a store directory::

    manifest.json                      settings, time frames, columns, every coin's category / rows / first / last
    raw_1h/<category>/<COIN>.parquet   the cleaned base candles (what the "store" source loader returns)
    <tf>/<category>/<COIN>.parquet     one coin's frame of time frame tf: OHLCV (float64) + feature columns (float32)

One file per coin and time frame keeps every file small (a 1 h coin of six years is about 10 MB), so a reader loads
only the coins it needs. ``build_store`` computes a frame with the very code of ``data.build`` (``coin_frames``) for
a build whose only time frame is tf, so a single-time-frame dataset built from the store equals the one built from
the raw candles (tests/data/test_feature_store.py).
"""

import argparse
import dataclasses
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.align import is_closed_mode, keep_full_bars
from nig_timenet_torch.data.coins import COINS_BY_CATEGORY
from nig_timenet_torch.data.settings import DataSettings
from nig_timenet_torch.data_io.lock import HoldoutLock, is_sealed, load_lock

__all__ = ["MANIFEST", "RAW_DIR", "STORE_TFS", "OTHER", "category_of", "build_store", "read_manifest",
           "store_coins", "read_raw", "read_frames", "check_compatible", "main"]

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
RAW_DIR = "raw_1h"
STORE_TFS = ("1h", "4h", "1d")
#: the category of a coin that is in no list of data.coins
OTHER = "Other"
FORMAT = 1
_CATEGORY = {coin: cat for cat, coins in COINS_BY_CATEGORY.items() for coin in coins}


def category_of(name: str) -> str:
    """The coin's category in data.coins, or OTHER."""
    return _CATEGORY.get(name, OTHER)


def _features_key(settings: DataSettings) -> dict:
    """The feature settings that decide the stored columns (exclude_from_features only selects among them)."""
    f = settings.to_dict()["features"]
    f.pop("exclude_from_features", None)
    return json.loads(json.dumps(f))


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].astype("float64" if c in OHLCV_COLUMNS else "float32")
    out.index.name = "timestamp"
    tmp = path.with_suffix(".tmp")
    out.reset_index().to_parquet(tmp, index=False)
    tmp.replace(path)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).set_index("timestamp")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC") if df.index.tz else df.index.tz_localize("UTC")
    return df


def _sealed_loader(loader, lock: HoldoutLock):
    """The loader with every bar at or after the lock's time seal cut off (so nothing sealed is ever computed)."""
    def load(name: str) -> pd.DataFrame:
        df = loader(name)
        return df[df.index < lock.time_seal]
    return load


def _tf_settings(settings: DataSettings, tf: str) -> DataSettings:
    """``settings`` with tf as the only time frame (the window size only gates too-short coins)."""
    w = settings.windows
    win = w.window_sizes.get(tf, w.window_sizes[w.tf_order[0]])
    return dataclasses.replace(settings, windows=dataclasses.replace(w, tf_order=(tf,), window_sizes={tf: win}))


def build_store(settings: DataSettings, out: str | Path, tfs: tuple[str, ...] = STORE_TFS, loader=None,
                lock: HoldoutLock | None = None, workers: int = 0, source_commit: str = "") -> dict:
    """Compute and write the store of ``settings``' coins (sealed coins and the sealed period left out) for every
    time frame in ``tfs``; returns the manifest (also written as ``out/manifest.json``)."""
    from nig_timenet_torch.data.build import _context, coin_frames
    from nig_timenet_torch.data.sources import make_loader, resolve_coins

    lock = lock or load_lock()
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    loader = _sealed_loader(loader or make_loader(settings.source), lock)
    names = [n for n in resolve_coins(settings.source) if not is_sealed(n, lock)]
    k = max(1, workers or settings.runtime.workers or 2)
    man = {"format": FORMAT, "created": pd.Timestamp.now(tz="UTC").isoformat(), "source_commit": source_commit,
           "producer": "nig_timenet_torch.data.feature_store", "time_seal": lock.time_seal.isoformat(),
           "lock_sha256": lock.sha256, "features": _features_key(settings), "data_settings": settings.to_dict(),
           "timeframes": list(tfs), "categories": {}, "raw": {}, "frames": {}}

    def raw_job(name):
        try:
            df = loader(name)
        except FileNotFoundError as e:
            return name, None, str(e)
        if df.empty:
            return name, None, "no bar before the time seal"
        cat = category_of(name)
        _write(df, root / RAW_DIR / cat / f"{name}.parquet")
        return name, {"category": cat, "rows": len(df), "first": str(df.index[0]), "last": str(df.index[-1])}, ""

    with ThreadPoolExecutor(max_workers=k) as pool:
        for name, info, why in pool.map(raw_job, names):
            if info is None:
                man["raw"].setdefault("_skipped", {})[name] = why
            else:
                man["raw"][name] = info
                man["categories"].setdefault(info["category"], []).append(name)
    kept = [n for n in names if n in man["raw"]]
    for tf in tfs:
        t0 = time.time()
        s_tf = _tf_settings(settings, tf)
        ctx = _context(kept, loader, s_tf, lock)
        entry = {"columns": None, "coins": {}, "skipped": {}}

        def job(name, s_tf=s_tf, ctx=ctx, tf=tf):
            _raw, dfs, why = coin_frames(name, loader, ctx, s_tf)
            if dfs is None:
                return name, None, why
            df = dfs[tf]
            cat = category_of(name)
            _write(df, root / tf / cat / f"{name}.parquet")
            return name, (list(df.columns), {"category": cat, "rows": len(df), "first": str(df.index[0]),
                                             "last": str(df.index[-1])}), ""

        with ThreadPoolExecutor(max_workers=k) as pool:
            for name, got, why in pool.map(job, kept):
                if got is None:
                    entry["skipped"][name] = why
                    continue
                cols, info = got
                if entry["columns"] is None:
                    entry["columns"] = cols
                elif cols != entry["columns"]:
                    raise ValueError(f"{name} {tf}: columns differ from the other coins': {cols}")
                entry["coins"][name] = info
        man["frames"][tf] = entry
        log.info("store %s: %d coins (%d skipped) in %.0f s", tf, len(entry["coins"]), len(entry["skipped"]),
                 time.time() - t0)
        (root / MANIFEST).write_text(json.dumps(man, indent=1))
    (root / MANIFEST).write_text(json.dumps(man, indent=1))
    return man


def read_manifest(root: str | Path) -> dict:
    path = Path(root) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"no feature store at {root} ({MANIFEST} is missing)")
    return json.loads(path.read_text())


def store_coins(root: str | Path, categories: tuple[str, ...] = ()) -> list[str]:
    """The coins of the store that have raw candles (only those of ``categories`` when given), sorted."""
    man = read_manifest(root)
    unknown = [c for c in categories if c not in man["categories"]]
    if unknown:
        raise ValueError(f"categories {unknown} are not in the store; it has {sorted(man['categories'])}")
    return sorted(n for n, info in man["raw"].items() if not n.startswith("_")
                  and (not categories or info["category"] in categories))


def _coin_path(root: Path, part: str, name: str, info: dict) -> Path:
    if name not in info:
        raise FileNotFoundError(f"[{name}] is not in the feature store's {part} ({root})")
    return root / part / info[name]["category"] / f"{name}.parquet"


def read_raw(root: str | Path, name: str, man: dict | None = None) -> pd.DataFrame:
    """One coin's stored base candles (UTC index, OHLCV)."""
    root = Path(root)
    man = man or read_manifest(root)
    return _read(_coin_path(root, RAW_DIR, name, man["raw"]))


def check_compatible(settings: DataSettings, man: dict) -> None:
    """Raise unless a build with ``settings`` may read this store: the same feature settings and its time frames."""
    if _features_key(settings) != man["features"]:
        mine, theirs = _features_key(settings), man["features"]
        diff = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        raise ValueError(f"the feature store was built with other feature settings (differ in {diff}); build it "
                         "again with these settings or build from the raw candles (source kind 'files')")
    missing = [tf for tf in settings.windows.tf_order if tf not in man["frames"]]
    if missing:
        raise ValueError(f"the feature store has no frames of {missing} (it has {list(man['frames'])})")


def read_frames(settings: DataSettings, name: str, man: dict | None = None) -> dict[str, pd.DataFrame]:
    """{tf: the coin's stored frame} for every time frame of the build, within source.start / source.end; in
    "closed" mode a higher frame keeps only its complete bars (as data.align.resample_frames does)."""
    root = Path(settings.source.root)
    man = man or read_manifest(root)
    w, s = settings.windows, settings.source
    out = {}
    for tf in w.tf_order:
        df = _read(_coin_path(root, tf, name, man["frames"][tf]["coins"]))
        if s.start:
            df = df[df.index >= pd.Timestamp(s.start, tz="UTC")]
        if s.end:
            df = df[df.index < pd.Timestamp(s.end, tz="UTC")]
        out[tf] = df
    if is_closed_mode(w):
        base_tf = w.tf_order[0]
        base = out[base_tf]
        for tf in w.tf_order[1:]:
            out[tf] = keep_full_bars(out[tf], base.index, tf, base_tf)
    return out


def _summary(man: dict) -> str:
    lines = [f"store format {man['format']}, created {man['created']}, time seal {man['time_seal']}",
             "categories: " + ", ".join(f"{c} {len(v)}" for c, v in sorted(man["categories"].items()))]
    for tf, e in man["frames"].items():
        lines.append(f"{tf}: {len(e['coins'])} coins, {len(e['columns'] or [])} columns, "
                     f"{sum(i['rows'] for i in e['coins'].values())} rows, {len(e['skipped'])} skipped")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nig_timenet_torch.data.feature_store",
                                 description="Build or describe a raw (unscaled) feature store.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="compute every coin's frames and write the store")
    b.add_argument("--config", required=True, help="a DataSettings JSON (its source, features, windows)")
    b.add_argument("--out", required=True)
    b.add_argument("--tfs", default=",".join(STORE_TFS))
    b.add_argument("--workers", type=int, default=0)
    b.add_argument("--source-commit", default="")
    i = sub.add_parser("info", help="print a store's summary")
    i.add_argument("root")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.cmd == "info":
        print(_summary(read_manifest(a.root)))
        return 0
    settings = DataSettings.from_dict(json.loads(Path(a.config).read_text()))
    man = build_store(settings, a.out, tuple(t.strip() for t in a.tfs.split(",") if t.strip()),
                      workers=a.workers, source_commit=a.source_commit)
    print(_summary(man))
    return 0


if __name__ == "__main__":
    sys.exit(main())
