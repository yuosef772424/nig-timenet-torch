"""Column engine: computes the missing or stale columns of a store frame, coin by coin, and loads them as memmaps.

PURPOSE:  `ensure(store, frame, specs, workers, report)` writes cols/<frame>/<name>/<fp16>/<output>.npy (FrameView
          layout, float32) + column.json for the specs not on disk; `load(store, frame, spec)` maps the outputs.
TAGS:     column engine, ensure, load, fingerprint, stale, memmap, per coin, workers, Bars.col, P3
PITFALLS: `store` is a path, a RawStore or a FrameView of the frame (reused, not rebuilt); inputs of a fingerprint =
          the store source fingerprint + a digest of the store layout (coins and rows: a
          coin added shifts every row) + the fingerprints of the columns it calls through Bars.col, found by a dry run
          on the first coin's first rows and checked against the real run; the FrameView of the frame holds every
          coin's bars in RAM (the lead's layout); a column is written to <fp16>.tmp and renamed, so a cut run leaves no
          half column; NaN is forced before `warmup` rows of every coin; a scope="panel" column
          is computed in ONE call over every coin of the frame (no Bars.col inputs).
"""

import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.components import fingerprint
from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.columns import catalog as _catalog  # noqa: F401  (registers the columns)
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.reader import RawStore, open_store

__all__ = ["ensure", "load", "column_dir", "base_inputs", "VERSION"]

VERSION = 1
_DRY_ROWS = 2000


def _store(store) -> RawStore:
    return store if isinstance(store, RawStore) else open_store(store)


def _open(store, frame: str) -> tuple[RawStore, FrameView]:
    """(RawStore, FrameView of `frame`) from a path, a RawStore, or an already built FrameView (reused, not rebuilt)."""
    if isinstance(store, FrameView):
        if store.frame != frame:
            raise ValueError(f"the FrameView is of frame {store.frame!r}, asked for {frame!r}")
        return store.store, store
    st = _store(store)
    return st, FrameView(st, frame)


def _layout_digest(store: RawStore) -> str:
    raw = (store.path / "coins.json").read_bytes()
    return hashlib.sha256(raw).hexdigest()


def _base_inputs(store: RawStore) -> dict:
    return {"__source__": str(store.manifest.get("source_fingerprint", "")), "__layout__": _layout_digest(store),
            "__built__": str(store.manifest.get("created_utc", ""))}   # a rebuilt store never reuses old columns


def base_inputs(store) -> dict:
    """What every column fingerprint of the store starts from: the source fingerprint, the layout digest and the
    store's build time (raw bars rewritten with the same layout still invalidate every column)."""
    return _base_inputs(_store(store))


def _shaped(comp, p, out, n: int, who: str = "") -> np.ndarray:
    """(n, k) float64 copy of a column's result, NaN before the warm-up rows; the shape is checked."""
    n_out = len(comp.decl["outputs"](p))
    out = np.asarray(out, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.shape != (n, n_out):
        raise ValueError(f"column {comp.name!r}{who} returned shape {out.shape}, expected ({n}, {n_out})")
    out = out.copy()
    out[: int(comp.decl["warmup"](p))] = np.nan
    return out


def _call_fn(comp, p, bars_cols: dict, frame_ms: int, resolver) -> np.ndarray:
    """Run the column on one coin; (n, k) float64."""
    bars = Bars("", "", bars_cols, frame_ms, resolver)
    return _shaped(comp, p, comp.fn(bars, p), bars.n)


def _dry_value(comp, p, bars_cols: dict, frame_ms: int, record: list | None = None) -> np.ndarray:
    """Run a column on a small slice; the specs it calls are appended to `record`; (n,) or (n, k)."""
    def resolver(spec):
        if record is not None:
            record.append(dict(spec))
        dcomp, dp = COLUMNS.resolve(spec)
        return _dry_value(dcomp, dp, bars_cols, frame_ms)

    res = _call_fn(comp, p, bars_cols, frame_ms, resolver)
    return res[:, 0] if res.shape[1] == 1 else res


def _dry_deps(comp, p, view: FrameView) -> list[dict]:
    """The column specs `comp` calls through Bars.col, found by running it on the first coin's first rows."""
    first = next((n for n in view.coins if view.span(n)[1] > view.span(n)[0]), None)
    if first is None:
        return []
    bars = {k: np.asarray(v)[:_DRY_ROWS] for k, v in view.bars(first).items()}
    seen: list[dict] = []
    _dry_value(comp, p, bars, view.frame_ms, seen)
    return seen


def _resolve(spec, view: FrameView, base: dict, cache: dict) -> dict:
    """{comp, p, fp, deps: [(spec, fp)], rel} of one spec; dependencies resolved first (cycles raise)."""
    comp, p = COLUMNS.resolve(spec)
    key = json.dumps({"name": comp.name, "params": cfg.to_dict(p)}, sort_keys=True, default=repr)
    if key in cache:
        if cache[key] is None:
            raise RecursionError(f"column {comp.name!r} depends on itself")
        return cache[key]
    cache[key] = None
    dry = [] if comp.decl.get("scope", "coin") == "panel" else _dry_deps(comp, p, view)
    deps = [(d, _resolve(d, view, base, cache)) for d in dry]
    inputs = {**base, **{f"{d['name']}:{r['fp'][:16]}": r["fp"] for d, r in deps}}
    fp = fingerprint(comp, p, inputs)
    rec = {"comp": comp, "p": p, "fp": fp, "deps": deps, "inputs": inputs,
           "rel": f"{view.frame}/{comp.name}/{fp[:16]}", "spec": {"name": comp.name, "params": cfg.to_dict(p)}}
    cache[key] = rec
    return rec


def column_dir(store, frame: str, spec) -> Path:
    """Folder of a spec's column files (it may not exist yet: call `ensure` first)."""
    st, view = _open(store, frame)
    return st.path / "cols" / _resolve(spec, view, _base_inputs(st), {})["rel"]


def _outputs(rec) -> tuple[str, ...]:
    return tuple(rec["comp"].decl["outputs"](rec["p"]))


def _maps(path: Path, rec, mode: str) -> dict:
    return {o: np.load(path / f"{o}.npy", mmap_mode=mode) for o in _outputs(rec)}


def _open_out(tmp: Path, rec, n: int) -> dict:
    dtype = np.dtype(rec["comp"].decl.get("dtype", "float32"))
    return {o: np.lib.format.open_memmap(tmp / f"{o}.npy", mode="w+", dtype=dtype, shape=(n,))
            for o in _outputs(rec)}


def _coin_job(name: str, rec, view: FrameView, root: Path, out: dict) -> int:
    """Compute one coin and write its rows into the open output memmaps."""
    s, e = view.span(name)
    if e == s:
        return 0
    bars_cols = view.bars(name)
    called: list[str] = []

    def resolver(spec):
        dep = _find(rec, spec)
        called.append(dep["fp"])
        dmaps = _maps(root / "cols" / dep["rel"], dep, "r")
        arr = np.stack([np.asarray(dmaps[o][s:e], dtype=np.float64) for o in _outputs(dep)], axis=1)
        return arr[:, 0] if arr.shape[1] == 1 else arr

    res = _call_fn(rec["comp"], rec["p"], bars_cols, view.frame_ms, resolver)
    want = sorted(r["fp"] for _, r in rec["deps"])
    if sorted(set(called)) != sorted(set(want)):
        raise RuntimeError(f"column {rec['comp'].name!r} on {name}: it called other columns than the dry run found")
    for k, o in enumerate(_outputs(rec)):
        out[o][s:e] = res[:, k].astype(out[o].dtype)
    return e - s


def _find(rec, spec) -> dict:
    comp, p = COLUMNS.resolve(spec)
    want = {"name": comp.name, "params": cfg.to_dict(p)}
    for d, r in rec["deps"]:
        if {"name": d["name"], "params": cfg.to_dict(COLUMNS.resolve(d)[1])} == want:
            return r
    raise RuntimeError(f"column {rec['comp'].name!r} called {spec!r}, which the dry run did not see")


def _fill_coin(rec, view: FrameView, store: RawStore, out: dict, workers: int) -> None:
    """Per-coin columns: one coin at a time per worker."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(lambda n: _coin_job(n, rec, view, store.path, out), view.coins))


def _fill_panel(rec, view: FrameView, store: RawStore, out: dict, workers: int) -> None:
    """Panel columns (decl scope="panel"): one call over every coin's bars of the frame, results scattered back."""
    comp, p = rec["comp"], rec["p"]
    live = [n for n in view.coins if view.span(n)[1] > view.span(n)[0]]
    panel = {n: Bars(n, view.frame, view.bars(n), view.frame_ms) for n in live}
    res = comp.fn(panel, p)
    if set(res) != set(live):
        raise ValueError(f"panel column {comp.name!r} returned coins {sorted(set(res) ^ set(live))[:5]} wrongly")
    for n in live:
        s, e = view.span(n)
        arr = _shaped(comp, p, res[n], e - s, f" for {n}")
        for k, o in enumerate(_outputs(rec)):
            out[o][s:e] = arr[:, k].astype(out[o].dtype)


_FILLERS = {"coin": _fill_coin, "panel": _fill_panel}


def _build(rec, view: FrameView, store: RawStore, workers: int) -> float:
    t0 = time.monotonic()
    final = store.path / "cols" / rec["rel"]
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    out = _open_out(tmp, rec, view.n)
    _FILLERS[rec["comp"].decl.get("scope", "coin")](rec, view, store, out, workers)
    for m in out.values():
        m.flush()
    comp, p = rec["comp"], rec["p"]
    meta = {"name": comp.name, "params": cfg.to_dict(p), "frame": view.frame, "outputs": list(_outputs(rec)),
            "kinds": list(comp.decl["kinds"](p)), "warmup": int(comp.decl["warmup"](p)), "look": comp.decl["look"],
            "inputs": rec["inputs"], "fingerprint": rec["fp"], "version": VERSION, "rows": view.n,
            "dtype": str(np.dtype(comp.decl.get("dtype", "float32")))}
    (tmp / "column.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(final)
    return time.monotonic() - t0


def _done(store: RawStore, rec) -> bool:
    return (store.path / "cols" / rec["rel"] / "column.json").is_file()


def _order(recs: list) -> list:
    """Dependencies before their dependents, each record once."""
    seen, out = set(), []

    def visit(r):
        if r["fp"] in seen:
            return
        seen.add(r["fp"])
        for _, d in r["deps"]:
            visit(d)
        out.append(r)

    for r in recs:
        visit(r)
    return out


def ensure(store, frame: str, specs, workers: int = 1, report=print) -> dict:
    """Make every column of `specs` exist for `frame` (missing or stale ones are computed, the rest untouched); returns
    {"<name>/<fp16>": folder} per spec (and per column they depend on)."""
    st, view = _open(store, frame)
    base, cache = _base_inputs(st), {}
    recs = _order([_resolve(s, view, base, cache) for s in specs])
    paths = {}
    for rec in recs:
        path = st.path / "cols" / rec["rel"]
        label = rec["rel"].split("/", 1)[1]
        if _done(st, rec):
            report(f"column {label}: ok (cached)")
        else:
            secs = _build(rec, view, st, workers)
            report(f"column {label}: ok {view.n:,} rows x {len(_outputs(rec))} outputs in {secs:.1f}s")
        paths[label] = path
    return paths


def load(store, frame: str, spec) -> dict:
    """{output: read-only memmap (FrameView rows)} of a column that `ensure` has written."""
    st, view = _open(store, frame)
    rec = _resolve(spec, view, _base_inputs(st), {})
    if not _done(st, rec):
        raise FileNotFoundError(f"column {rec['rel']} is not built: call column_engine.ensure(store, {frame!r}, specs)")
    return _maps(st.path / "cols" / rec["rel"], rec, "r")
