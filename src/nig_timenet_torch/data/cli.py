"""nig-data command line

PURPOSE: Build, fetch, show the resolved settings of the native data pipeline, or build the raw bar store, from the
    command line (python -m nig_timenet_torch.data.cli).
TAGS: cli, nig-data, console script, build, fetch, store, raw bar store, coins file, artifact coins, archive coins,
    settings override
PITFALLS: an entry point declared in pyproject.toml: nothing imports it, so the G8 orphan scan reads the script
    table; unknown dotted keys raise.

``python -m nig_timenet_torch.data.cli``: build or download data from the command line.

    build  [--preset NAME ...] [--config FILE.json] [--set dotted.key=VALUE ...]
           builds the dataset and writes it when output.path is set
    fetch  the same options; downloads the candles of the configured coins (SourceSettings.fetch) and stops
    show   print the resolved settings as JSON
    coins  --from-artifact DIR   print the coin names of an artifact's asset_bounds (metadata only), one per line
    coins  --from-archive [--quote Q]   print every USD-M futures symbol of the Binance archive ending with Q
           (default USDT; "" = any quote; dated contracts left out), one per line
    store  [--config FILE.json] [--set key=VALUE ...] [--coins-file FILE]
           builds the raw bar store (data/store: StoreSettings keys, e.g. out, source, workers, base_frame);
           --coins-file replaces the coins; sealed coins are dropped; a second run resumes finished coins
    store-info --store DIR [--frame F]   summary of a built store: coins, rows, span, QC counts (and the bars of
           frame F), and the coins with stale
           (dead / flat zero-volume) bars, worst first
    store-columns --store DIR --frame F --columns FILE.json [--workers N]
           computes the column specs of the JSON list ({"name", "params"} each) for frame F into the store's cols/
           (only the missing or stale ones; data/store/column_engine.py)
    store-index --store DIR --index FILE.json [--workers N]
           FILE.json = {"index": IndexSettings, "inputs": [column specs], "targets": [column specs]}; computes the
           filter / target columns, builds the sample index and prints per role its samples, coins, first / last
           anchor time and the target reports (data/store/sample_set.py)
    store-batches --store DIR --channel FILE.json --out DIR [--workers N]
           FILE.json = ChannelSettings without "store" (index, inputs, targets, normalizer, device, ...); builds the
           channel, fits the normaliser on the train role, prints the spec and the shapes per role, and saves the
           batches of each role to OUT/<role>/ (the prepared mode; data/store/channel.py)
    fetch  --coins-file FILE     one symbol per line (blank lines and # comments ignored) replaces source.coins;
           sealed coins are dropped and their count printed
"""

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.data.build import feature_order
from nig_timenet_torch.data.fetch import Http, archive_symbols, fetch_all
from nig_timenet_torch.data.pipeline import build_artifact
from nig_timenet_torch.data.presets import PRESETS, preset
from nig_timenet_torch.data.settings import DataSettings
from nig_timenet_torch.data.sources import resolve_coins
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.channel import ChannelSettings, StoreChannel, save_batches
from nig_timenet_torch.data.store.column_engine import ensure as ensure_columns
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.index import IndexSettings
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.sample_set import build_samples
from nig_timenet_torch.data.store.settings import StoreSettings, read_coins_file
from nig_timenet_torch.data_io.lock import is_sealed, load_lock

__all__ = ["main", "settings_from_args", "artifact_coins", "read_coins_file"]


def _value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def settings_from_args(presets: list[str], config: str = "", sets: list[str] = ()) -> DataSettings:
    """presets, then a JSON file, then ``key=value`` overrides, applied in that order."""
    base = DataSettings.from_dict(json.loads(Path(config).read_text(encoding="utf-8"))) if config else None
    s = preset(*presets, base=base)
    patch = {}
    for item in sets:
        key, sep, val = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects dotted.key=VALUE, got {item!r}")
        patch[key] = _value(val)
    return s.updated(patch) if patch else s


def artifact_coins(directory: str) -> list[str]:
    """Coin names of an artifact's ``asset_bounds``, read from meta.pkl only (no array is loaded)."""
    meta_path = Path(directory) / "meta.pkl"
    if not meta_path.is_file():
        raise SystemExit(f"no meta.pkl in {directory}: not an npy_dir artifact")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)   # trusted: written by the project's own pipeline
    if "asset_bounds" not in meta:
        raise SystemExit(f"{meta_path} has no asset_bounds")
    return [str(b["name"]) for b in meta["asset_bounds"]]


def _coins(a) -> int:
    if bool(a.from_artifact) == a.from_archive:
        raise SystemExit("coins needs exactly one of --from-artifact DIR or --from-archive")
    names = archive_symbols(Http(), a.quote) if a.from_archive else artifact_coins(a.from_artifact)
    print("\n".join(names))
    return 0


def _store(a) -> int:
    """Build the raw bar store: StoreSettings from --config, then --set key=value, then --coins-file."""
    base = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else {}
    patch = {}
    for item in a.sets:
        key, sep, val = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=VALUE, got {item!r}")
        patch[key] = _value(val)
    if a.coins_file:
        patch["coins_file"] = a.coins_file
        patch["coins"] = []
    s = StoreSettings.from_dict(base)
    s = s.updated(patch) if patch else s
    manifest = build_store(s)
    print(f"store written to {s.out} ({manifest['rows']} rows, {manifest['coins']} coins)")
    return 0


def _utc(ms) -> str:
    return "-" if ms is None else str(pd.Timestamp(int(ms), unit="ms", tz="UTC"))[:16]


def _store_info(a) -> int:
    """Print the store summary and the coins with stale bars (most first)."""
    if not a.store:
        raise SystemExit("store-info needs --store DIR")
    st = open_store(a.store)
    m = st.manifest
    report = json.loads((Path(a.store) / "qc_report.json").read_text(encoding="utf-8"))
    print(f"{m['coins']} coins, {m['rows']:,} rows of {m['base_frame']}, up to {_utc(m['max_ts'])} UTC; "
          f"time seal {m['time_seal']}; {len(m['sealed_dropped'])} sealed coins dropped")
    totals = {}
    for r in report.values():
        for k, v in r["qc"].items():
            totals[k] = totals.get(k, 0) + v
    print("qc bars: " + ", ".join(f"{k} {v:,}" for k, v in sorted(totals.items())))
    if a.frame:
        fv = FrameView(st, a.frame)
        print(f"frame {a.frame}: {fv.n:,} full bars; marked: "
              + ", ".join(f"{k} {int(fv.qc(k).sum()):,}" for k in sorted(m["qc"])))
    stale = sorted(((r["qc"].get("stale", 0), n) for n, r in report.items() if r["qc"].get("stale", 0)), reverse=True)
    print(f"{len(stale)} coins with stale bars (name, stale bars / rows, last real trade):")
    for k, n in stale:
        c = st.info(n)
        print(f"  {n}: {k:,} / {c['rows']:,}, last real trade {_utc(c['last_real_ts'])}")
    return 0


def _store_columns(a) -> int:
    """Compute the column specs of --columns for --frame into the store (missing or stale ones only)."""
    if not (a.store and a.frame and a.columns):
        raise SystemExit("store-columns needs --store DIR, --frame F and --columns FILE.json")
    specs = json.loads(Path(a.columns).read_text(encoding="utf-8"))
    ensure_columns(a.store, a.frame, specs, workers=a.workers)
    return 0


def _store_index(a) -> int:
    """Build the sample index of --index (JSON: index settings, inputs, targets) and print it per role."""
    if not (a.store and a.index):
        raise SystemExit("store-index needs --store DIR and --index FILE.json")
    d = json.loads(Path(a.index).read_text(encoding="utf-8"))
    ix, reports = build_samples(a.store, IndexSettings.from_dict(d["index"]), tuple(d.get("inputs", ())),
                                tuple(d.get("targets", ())), workers=a.workers)
    for role, pos in ix.roles.items():
        t = ix.time[pos]
        span = f"{_utc(int(t.min()))} .. {_utc(int(t.max()))} UTC" if len(t) else "empty"
        print(f"role {role}: {len(pos):,} samples, {len(np.unique(ix.coin[pos]))} coins, anchors {span}")
        for key, rep in ((k, r[role]) for k, r in reports.items()):
            if rep["n"]:
                print(f"  {key}: n {rep['n']:,} mean {rep['mean']:.5f} std {rep['std']:.5f} up {rep['up']:.3f} "
                      f"down {rep['down']:.3f} always-up acc {rep['always_up_accuracy']:.3f} "
                      f"zero-forecast MAE {rep['zero_forecast_mae']:.5f}")
    return 0


def _store_batches(a) -> int:
    """Build the channel of --channel on --store, fit on train, save the batches of every role under --out."""
    if not (a.store and a.channel and a.out):
        raise SystemExit("store-batches needs --store DIR, --channel FILE.json and --out DIR")
    d = json.loads(Path(a.channel).read_text(encoding="utf-8"))
    ch = StoreChannel(ChannelSettings.from_dict({**d, "store": a.store}))
    ix = ch.index()
    train = "train" if "train" in ix.roles else next(iter(ix.roles))
    ch.fit(ix.role(train))
    s = ch.spec
    print(f"channel: window {s.window}, inputs {list(s.inputs)}, labels {list(s.label_keys)}, "
          f"normalizer {s.normalizer} (fitted on role {train}), store {s.store_fingerprint[:16]}")
    for role in ix.roles:
        sub = ix.role(role)
        out = save_batches(ch, sub, Path(a.out) / role)
        print(f"role {role}: x {(len(sub), s.window, len(s.inputs))}, y {(len(sub), len(s.label_keys))} -> {out}")
    return 0


_NO_SETTINGS = {"coins": _coins, "store": _store, "store-info": _store_info, "store-columns": _store_columns,
                "store-index": _store_index, "store-batches": _store_batches}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nig_timenet_torch.data.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("build", "fetch", "show", *_NO_SETTINGS))
    ap.add_argument("--preset", action="append", default=[], choices=sorted(PRESETS))
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--from-artifact", default="", help="coins: the artifact folder to list")
    ap.add_argument("--store", default="", help="store-info: the store folder")
    ap.add_argument("--frame", default="", help="store-info: also count the bars of this frame (e.g. 4h)")
    ap.add_argument("--columns", default="", help="store-columns: JSON file, a list of column specs")
    ap.add_argument("--index", default="", help="store-index: JSON file {index, inputs, targets}")
    ap.add_argument("--channel", default="", help="store-batches: JSON file, the channel settings")
    ap.add_argument("--out", default="", help="store-batches: the folder the batches are saved to")
    ap.add_argument("--workers", type=int, default=1, help="store-columns: coins computed in parallel")
    ap.add_argument("--from-archive", action="store_true", help="coins: list the Binance USD-M futures archive")
    ap.add_argument("--quote", default="USDT", help="coins --from-archive: keep symbols ending with this")
    ap.add_argument("--coins-file", default="", help="fetch, store: file of symbols, one per line (replaces the coins)")
    a = ap.parse_args(argv)
    if a.command in _NO_SETTINGS:   # commands that need no data settings
        return _NO_SETTINGS[a.command](a)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = settings_from_args(a.preset, a.config, a.sets)
    if a.command == "show":
        print(json.dumps(s.to_dict(), indent=2, default=list))
        _ = feature_order(s)
        return 0
    if a.command == "fetch":
        lock = load_lock()
        if a.coins_file:
            s = s.updated({"source.coins": read_coins_file(a.coins_file)})
        resolved = resolve_coins(s.source)
        names = [n for n in resolved if not is_sealed(n, lock)]
        if a.coins_file:
            print(f"{len(resolved) - len(names)} sealed coins dropped from {a.coins_file}")
        added = fetch_all(s.source, names)
        print(f"{sum(added.values())} rows added for {len(added)} coins")
        return 0
    _, manifest = build_artifact(s)
    if manifest:
        print(f"written to {s.output.directory or s.output.path} ({manifest['export']['rows']} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
