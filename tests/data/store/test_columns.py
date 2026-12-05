"""Column engine and the first columns: round trip, incremental files, fingerprints, inputs, leakage, parity."""

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.data.indicators import add_indicators
from nig_timenet_torch.data.lower_timeframe import log_move_windows
from nig_timenet_torch.data.settings import FeatureSettings
from nig_timenet_torch.data.store import column_engine as eng
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.columns import COLUMNS, KINDS, LOOKS, Bars
from nig_timenet_torch.data.store.columns.indicator import FAMILY_KINDS, _kind_of
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.reporter import BuildReporter
from nig_timenet_torch.data.store.settings import StoreSettings

LM = {"name": "log_moves"}
LV = {"name": "log_volume"}
RSI = {"name": "indicator", "params": {"name": "rsi", "value": 14}}
NATR = {"name": "indicator", "params": {"name": "natr", "value": 14}}


@dataclass(frozen=True)
class TDoubleParams:
    k: float = 2.0


@COLUMNS.register("t_double_close_move", params=TDoubleParams, description="test: k * log_moves c (calls a column)",
                  outputs=lambda p: ("x",), kinds=lambda p: ("log_return",), warmup=lambda p: 1, look="past")
def t_double_close_move(bars: Bars, p: TDoubleParams) -> np.ndarray:
    return p.k * bars.col(LM)[:, 3]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = tmp_path_factory.mktemp("colstore") / "s"
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 4, "seed": 3}}, coins=("P1USDT", "P2USDT"),
                      out=str(out), workers=1)
    build_store(s, BuildReporter(2, out=lambda line: None))
    return open_store(out)


def fresh_store(tmp_path):
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 3}}, coins=("P1USDT", "P2USDT"),
                      out=str(tmp_path / "s"), workers=1)
    build_store(s, BuildReporter(2, out=lambda line: None))
    return open_store(tmp_path / "s")


def digest(path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir())}


def test_registered_kinds_and_looks_are_valid():
    for name in COLUMNS.names():
        comp = COLUMNS.get(name)
        required = {f.name: 2 for f in dataclasses.fields(comp.params)
                    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
        p = comp.params(**required)   # e.g. a target's horizon has no default
        kinds = comp.decl["kinds"](p)
        assert len(kinds) == len(comp.decl["outputs"](p)) and set(kinds) <= set(KINDS), name
        assert comp.decl["look"] in LOOKS


def test_unknown_indicator_family_raises():
    with pytest.raises(ValueError, match="no kind"):
        _kind_of("not_a_family", "X_1")
    assert set(FAMILY_KINDS) >= {"rsi", "natr", "atr", "macd", "bbands"}
    comp, p = COLUMNS.resolve({"name": "indicator", "params": {"name": "bbands", "value": 20}})
    assert comp.decl["kinds"](p) == ("price_level",) * 3 + ("ratio", "osc_signed")


def test_round_trip(store, tmp_path):
    lines = []
    paths = eng.ensure(store, "15m", [LM, LV, RSI], workers=2, report=lines.append)
    assert len(lines) == 3 and all(ln.startswith("column ") for ln in lines)
    view = FrameView(store, "15m")
    out = eng.load(store, "15m", LM)
    assert list(out) == ["o", "h", "l", "c"] and out["c"].dtype == np.float32 and out["c"].shape == (view.n,)
    s, e = view.span("P2USDT")
    cl = view.bars("P2USDT")["close"]
    np.testing.assert_allclose(out["c"][s + 1:e], np.log(cl[1:] / cl[:-1]), rtol=1e-5, atol=1e-7)
    assert np.isnan(out["c"][s]) and np.isnan(out["c"][0])      # NaN before warmup, per coin
    meta = json.loads((next(iter(paths.values())) / "column.json").read_text())
    assert meta["warmup"] in (0, 1, 14) and meta["version"] == eng.VERSION and meta["frame"] == "15m"
    rsi = eng.load(store, "15m", RSI)
    assert list(rsi) == ["RSI_14"] and np.isnan(rsi["RSI_14"][:14]).all() and np.isfinite(rsi["RSI_14"][s + 14:e]).all()
    # a coarser frame has its own folder and layout
    eng.ensure(store, "1h", [LM], report=lambda line: None)
    assert eng.load(store, "1h", LM)["c"].shape == (FrameView(store, "1h").n,)
    with pytest.raises(FileNotFoundError, match="not built"):
        eng.load(store, "1h", LV)


def test_adding_a_column_leaves_the_first_untouched(tmp_path):
    st = fresh_store(tmp_path)
    p1 = eng.ensure(st, "15m", [LM], report=lambda line: None)
    before = digest(next(iter(p1.values())))
    mtimes = {p.name: p.stat().st_mtime_ns for p in next(iter(p1.values())).iterdir()}
    lines = []
    p2 = eng.ensure(st, "15m", [LM, LV], report=lines.append)
    assert "cached" in lines[0] and "cached" not in lines[1]      # first one not recomputed, second computed
    folder = next(iter(p1.values()))
    assert digest(folder) == before and {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == mtimes
    assert len(p2) == 2


def test_changed_param_gives_a_new_fingerprint_folder(tmp_path):
    st = fresh_store(tmp_path)
    a = eng.ensure(st, "15m", [RSI], report=lambda line: None)
    b = eng.ensure(st, "15m", [{"name": "indicator", "params": {"name": "rsi", "value": 7}}], report=lambda line: None)
    assert set(a) != set(b) and len(list((tmp_path / "s" / "cols" / "15m" / "indicator").iterdir())) == 2


def test_called_column_is_an_input(tmp_path):
    st = fresh_store(tmp_path)
    spec = {"name": "t_double_close_move"}
    paths = eng.ensure(st, "15m", [spec], report=lambda line: None)
    assert len(paths) == 2                                         # the dependency is built too
    key = next(k for k in paths if k.startswith("t_double"))
    meta = json.loads((paths[key] / "column.json").read_text())
    dep = json.loads((paths[next(k for k in paths if k.startswith("log_moves"))] / "column.json").read_text())
    assert dep["fingerprint"] in meta["inputs"].values() and "__source__" in meta["inputs"]
    base = eng.load(st, "15m", LM)["c"]
    got = eng.load(st, "15m", spec)["x"]
    np.testing.assert_allclose(got[1:], 2 * base[1:], rtol=1e-6, equal_nan=True)
    other = eng.ensure(st, "15m", [{"name": "t_double_close_move", "params": {"k": 3.0}}], report=lambda line: None)
    assert set(other) - set(paths) and len(other) == 2


def test_layout_change_makes_columns_stale(tmp_path):
    st = fresh_store(tmp_path)
    a = eng.ensure(st, "15m", [LM], report=lambda line: None)
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 3}}, coins=("P1USDT", "P2USDT", "P3USDT"),
                      out=str(tmp_path / "s"), workers=1)
    build_store(s, BuildReporter(3, out=lambda line: None))
    b = eng.ensure(tmp_path / "s", "15m", [LM], report=lambda line: None)
    assert set(a) != set(b)


@pytest.mark.parametrize("name", ["log_moves", "log_volume", "indicator", "t_double_close_move"])
def test_past_columns_do_not_look_ahead(name, store):
    comp = COLUMNS.get(name)
    assert comp.decl["look"] == "past"
    cols = {k: np.array(v) for k, v in store.bars("P1USDT").items()}
    n = len(cols["ts"])
    t = n // 2
    spec_params = {"indicator": {"name": "natr", "value": 14}}.get(name, {})
    p = COLUMNS.resolve({"name": name, "params": spec_params})[1]
    frame_ms = store.base_ms

    def run(c):
        def resolver(spec):
            dc, dp = COLUMNS.resolve(spec)
            return dc.fn(Bars("", "", c, frame_ms, resolver), dp)
        return np.asarray(comp.fn(Bars("", "", c, frame_ms, resolver), p), dtype=np.float64)

    base = run(cols)
    rng = np.random.default_rng(0)
    for k in ("open", "high", "low", "close", "volume"):
        cols[k] = cols[k].copy()
        cols[k][t + 1:] = cols[k][t + 1:] * (1 + rng.uniform(0.1, 1.0, n - t - 1))
    again = run(cols)
    np.testing.assert_array_equal(base[:t + 1], again[:t + 1])
    assert not np.array_equal(base[t + 1:], again[t + 1:], equal_nan=True)


# ---- parity with the current data pipeline ----
def _candles(view: FrameView, name: str) -> pd.DataFrame:
    b = view.bars(name)
    idx = pd.to_datetime(np.asarray(b["ts"]), unit="ms", utc=True)
    return pd.DataFrame({c: np.asarray(b[c], dtype=np.float64) for c in ("open", "high", "low", "close", "volume")},
                        index=idx)


def test_log_moves_parity_with_log_move_windows(store):
    eng.ensure(store, "15m", [LM], report=lambda line: None)
    view = FrameView(store, "15m")
    out = eng.load(store, "15m", LM)
    s, e = view.span("P1USDT")
    candles = _candles(view, "P1USDT")
    ends = candles.index.as_unit("ns").asi8[12:]
    x, valid = log_move_windows(candles, ends, "15min", 8, "15min")
    assert valid.all()
    rows = np.arange(12, e - s)
    diff = 0.0
    for j in range(8):
        for ch, col in enumerate(("h", "l", "c")):
            ours = out[col][s + rows - 7 + j].astype(np.float64)
            diff = max(diff, float(np.abs(ours - x[:, j, ch]).max()))
    assert diff < 1e-6, diff
    print("log_moves max abs diff", diff)


@pytest.mark.parametrize("frame", ["15m", "1h"])
def test_indicator_parity_with_add_indicators(store, frame):
    specs = [RSI, NATR]
    eng.ensure(store, frame, specs, report=lambda line: None)
    view = FrameView(store, frame)
    feats = cfg.from_dict(FeatureSettings, {"indicator_settings": {"rsi": [14], "natr": [14]},
                                         "custom": {"enabled": False}})
    s, e = view.span("P2USDT")
    old = add_indicators(_candles(view, "P2USDT"), feats, ("15m",))
    assert len(old) > 20
    pos = np.searchsorted(view.ts[s:e], old.index.as_unit("ms").asi8)
    diff = 0.0
    for spec, col in ((RSI, "RSI_14"), (NATR, "NATR_14")):
        ours = eng.load(store, frame, spec)[col][s:e][pos].astype(np.float64)
        diff = max(diff, float(np.abs(ours - old[col].to_numpy()).max()))
    assert diff < 1e-3, diff           # float32 storage of values up to 100
    print("indicator max abs diff", frame, diff)


def test_cli_store_columns(tmp_path):
    from nig_timenet_torch.data.cli import main
    fresh_store(tmp_path)
    spec = tmp_path / "cols.json"
    spec.write_text(json.dumps([LM, RSI]))
    assert main(["store-columns", "--store", str(tmp_path / "s"), "--frame", "15m", "--columns", str(spec)]) == 0
    assert eng.load(tmp_path / "s", "15m", RSI)["RSI_14"].shape[0] == FrameView(open_store(tmp_path / "s")).n
