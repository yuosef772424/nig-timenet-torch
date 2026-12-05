"""build_samples (filters, warm-up, targets through the column engine) and the store-index command."""

import json
from dataclasses import dataclass

import numpy as np
import pytest

from nig_timenet_torch.data.cli import main
from nig_timenet_torch.data.store import column_engine as eng
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.index import IndexSettings, build_index
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.sample_set import build_samples
from nig_timenet_torch.data.store.settings import StoreSettings

H = 3_600_000
W, HZ = 6, 3
ALL = {"all": {"start": "2025-01-01", "end": "2025-02-01"}}


@dataclass(frozen=True)
class TFilterParams:
    hours: int = 12


@COLUMNS.register("t_filter", params=TFilterParams, description="test: 1 in the first `hours` hours of the UTC day",
                  outputs=lambda p: ("keep",), kinds=lambda p: ("flag",), warmup=lambda p: 0, look="past")
def t_filter(bars: Bars, p: TFilterParams) -> np.ndarray:
    return ((bars.ts // H) % 24 < p.hours).astype(np.float64)


@dataclass(frozen=True)
class THoleParams:
    horizon: int = 3


@COLUMNS.register("t_hole", params=THoleParams, description="test target: 0, NaN on every 50th bar of a coin",
                  outputs=lambda p: ("hole",), kinds=lambda p: ("target",), warmup=lambda p: 0, look="future",
                  horizon=lambda p: p.horizon)
def t_hole(bars: Bars, p: THoleParams) -> np.ndarray:
    out = np.zeros(bars.n)
    out[7::50] = np.nan
    return out


def cfg(**kw) -> IndexSettings:
    return IndexSettings(window=W, horizon=HZ, frame="1h", roles=kw.pop("roles", ALL), **kw)


CLOSE_RET = {"name": "close_return", "params": {"horizon": HZ}}
FILT = {"name": "t_filter", "params": {"hours": 12}}


@pytest.fixture(scope="module")
def sdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("ss") / "s"
    build_store(StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"),
                              out=str(d), workers=1))
    return d


def test_filters_targets_and_report(sdir):
    lines = []
    ix, rep = build_samples(sdir, cfg(filters=(FILT,)), targets=(CLOSE_RET,), report=lines.append)
    view = FrameView(open_store(sdir), "1h")
    assert any("t_filter" in ln for ln in lines) and any("close_return" in ln for ln in lines)
    hours = (view.ts[ix.anchor] // H) % 24
    assert (hours < 12).all()
    plain, _ = build_samples(sdir, cfg(), targets=(CLOSE_RET,), report=lambda s: None)
    assert 0 < len(ix) < len(plain) and set(ix.anchor) == set(plain.anchor[(view.ts[plain.anchor] // H) % 24 < 12])
    r = rep["close_return.close_return"]["all"]
    assert set(rep) == {"close_return.close_return"} and r["n"] == len(ix) and r["n_nan"] == 0
    y = np.asarray(eng.load(sdir, "1h", CLOSE_RET)["close_return"], dtype=float)[ix.anchor]
    assert np.isclose(r["mean"], y.mean()) and np.isclose(r["zero_forecast_mae"], np.abs(y).mean())


def test_warmup_of_the_inputs_is_respected(sdir):
    rsi = {"name": "indicator", "params": {"name": "rsi", "value": 14}}
    ix, _ = build_samples(sdir, cfg(), inputs=(rsi,), report=lambda s: None)
    view = FrameView(open_store(sdir), "1h")
    for c, name in enumerate(view.coins):
        assert ix.anchor[ix.coin == c].min() == view.span(name)[0] + W - 1 + 14
    assert len(build_index(view, cfg())) > len(ix)


def test_nan_targets_are_dropped_and_roles_renumbered(sdir):
    roles = {"a": {"start": "2025-01-01", "end": "2025-01-10"}, "b": {"start": "2025-01-10", "end": "2025-02-01"}}
    hole = {"name": "t_hole", "params": {"horizon": HZ}}
    ix, rep = build_samples(sdir, cfg(roles=roles), targets=(hole,), report=lambda s: None)
    view = FrameView(open_store(sdir), "1h")
    full = build_index(view, cfg(roles=roles))
    local = ix.anchor - np.array([view.span(view.coins[c])[0] for c in ix.coin])
    assert len(ix) < len(full) and not ((local % 50 == 7) & (local >= 7)).any()
    assert len(ix) == len(full) - sum(1 for a in full.anchor if (a - view.span(view.coins[view.coin[a]])[0]) % 50 == 7)
    for k in roles:   # roles point at the same anchors as before the renumbering
        assert set(ix.anchor[ix.roles[k]]) <= set(full.anchor[full.roles[k]])
        assert rep["t_hole.hole"][k]["n"] == len(ix.roles[k]) and rep["t_hole.hole"][k]["n_nan"] == 0
    dup = {"name": "close_return", "params": {"horizon": HZ}}
    with pytest.raises(ValueError, match="report key"):
        build_samples(sdir, cfg(), targets=(dup, {"name": "close_return", "params": {"horizon": 2}}),
                      report=lambda s: None)


def test_one_frame_view_for_the_whole_call(sdir, monkeypatch):
    built = []
    orig = FrameView.__init__
    monkeypatch.setattr(FrameView, "__init__", lambda self, *a, **k: (built.append(1), orig(self, *a, **k))[1])
    build_samples(sdir, cfg(filters=(FILT,)), inputs=(CLOSE_RET,), targets=(CLOSE_RET,), report=lambda s: None)
    assert len(built) == 1
    view = FrameView(open_store(sdir), "1h")
    assert eng.column_dir(view, "1h", FILT) == eng.column_dir(sdir, "1h", FILT)
    with pytest.raises(ValueError, match="frame"):
        eng.load(view, "4h", FILT)


def test_bad_filter_column_raises(sdir):
    with pytest.raises(ValueError, match="exactly one"):
        build_samples(sdir, cfg(filters=({"name": "excursions", "params": {"horizon": HZ}},)), report=lambda s: None)


def test_store_index_command(sdir, tmp_path, capsys):
    f = tmp_path / "ix.json"
    roles = {"train": {"start": "2025-01-01", "end": "2025-01-10", "stride": 2},
             "val": {"start": "2025-01-10", "end": "2025-02-01"}}
    f.write_text(json.dumps({"index": {"window": W, "horizon": HZ, "frame": "1h", "roles": roles,
                                       "filters": [FILT]}, "targets": [CLOSE_RET]}))
    assert main(["store-index", "--store", str(sdir), "--index", str(f)]) == 0
    out = capsys.readouterr().out
    assert "role train:" in out and "role val:" in out and "2 coins, anchors 2025-01-01" in out
    assert "close_return.close_return: n " in out and "always-up acc" in out and "zero-forecast MAE" in out
    with pytest.raises(SystemExit):
        main(["store-index", "--store", str(sdir)])


@dataclass(frozen=True)
class TGapInParams:
    every: int = 40


@COLUMNS.register("t_gapin", params=TGapInParams, description="test input: 1, NaN on every `every`-th bar of a coin",
                  outputs=lambda p: ("g",), kinds=lambda p: ("ratio",), warmup=lambda p: 0, look="past")
def t_gapin(bars: Bars, p: TGapInParams) -> np.ndarray:
    out = np.ones(bars.n)
    out[20::p.every] = np.nan
    return out


def test_an_input_nan_inside_the_window_drops_exactly_those_anchors(sdir):
    s = cfg()
    full, _ = build_samples(sdir, s, inputs=(), targets=(CLOSE_RET,), report=lambda m: None)
    idx, _ = build_samples(sdir, s, inputs=({"name": "t_gapin"},), targets=(CLOSE_RET,), report=lambda m: None)
    view = FrameView(open_store(sdir), "1h")
    nan_rows = set()
    for name in view.coins:
        a, b = view.span(name)
        nan_rows |= {a + r for r in range(20, b - a, 40)}
    expect = [x for x in full.anchor if not any(x - W < r <= x for r in nan_rows)]
    assert list(idx.anchor) == expect and len(expect) < len(full.anchor)
