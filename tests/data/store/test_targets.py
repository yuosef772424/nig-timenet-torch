"""Target columns (close_return, excursions, dominant_excursion, excursion_ratio) and target_report."""

import numpy as np
import pytest

from nig_timenet_torch.core.schema import LAST_COLUMNS
from nig_timenet_torch.data import targets as legacy
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.columns import catalog as _catalog  # noqa: F401  (registers the targets)
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.index import IndexSettings, build_index
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.settings import StoreSettings
from nig_timenet_torch.data.store.target_report import target_report
from nig_timenet_torch.data.windows import _future

H = 3_600_000
HZ = 3


def run(name, bars, horizon=HZ):
    """Evaluate a registered column on `bars` the way the engine does (col() resolves through the registry)."""
    def resolve(spec):
        comp, p = COLUMNS.resolve(spec)
        return comp.fn(bars, p)

    bars._resolver = resolve
    comp, p = COLUMNS.resolve({"name": name, "params": {"horizon": horizon}})
    return comp.fn(bars, p), comp, p


def mk(high, low, close):
    n = len(close)
    return Bars("T", "1h", {"ts": np.arange(n, dtype=np.int64) * H, "open": np.array(close, float),
                            "high": np.array(high, float), "low": np.array(low, float),
                            "close": np.array(close, float), "volume": np.ones(n)}, H)


HIGH = [11, 12, 15, 13, 12, 18, 14]
LOW = [9, 8, 10, 7, 9, 11, 6]
CLOSE = [10, 11, 12, 10, 11, 14, 8]


def test_declarations():
    for name, outs in (("close_return", 1), ("excursions", 3), ("dominant_excursion", 2), ("excursion_ratio", 1)):
        _, comp, p = run(name, mk(HIGH, LOW, CLOSE))
        assert len(comp.decl["outputs"](p)) == outs and set(comp.decl["kinds"](p)) == {"target"}
        assert comp.decl["look"] == "future" and comp.decl["horizon"](p) == HZ and comp.decl["warmup"](p) == 0
    with pytest.raises(ValueError, match="horizon"):
        COLUMNS.resolve({"name": "close_return"})              # the horizon has no default


def test_close_return_by_hand():
    y, *_ = run("close_return", mk(HIGH, LOW, CLOSE))
    want = np.log(np.array([10, 11, 14, 8]) / np.array([10, 11, 12, 10]))   # t=0..3: c[t+3]/c[t]
    assert y.shape == (7,) and np.allclose(y[:4], want) and np.isnan(y[4:]).all()


def test_excursions_by_hand():
    y, *_ = run("excursions", mk(HIGH, LOW, CLOSE))
    assert y.shape == (7, 3)
    for t in range(4):
        up = np.log(max(HIGH[t + 1:t + 4]) / CLOSE[t])
        down = np.log(min(LOW[t + 1:t + 4]) / CLOSE[t])
        assert np.allclose(y[t], [up, down, np.log(CLOSE[t + 3] / CLOSE[t])])
    assert np.isnan(y[4:]).all()


def test_dominant_excursion_and_ratio_by_hand():
    b = mk(HIGH, LOW, CLOSE)
    ex, *_ = run("excursions", b)
    dom, *_ = run("dominant_excursion", b)
    rat, *_ = run("excursion_ratio", b)
    up, down = ex[:, 0], ex[:, 1]
    for t in range(4):
        assert dom[t, 0] == (1 if abs(up[t]) > abs(down[t]) else -1)
        assert np.isclose(dom[t, 1], max(abs(up[t]), abs(down[t])))
        assert np.isclose(rat[t], up[t] / (up[t] + abs(down[t])))
    assert np.isnan(dom[4:]).all() and np.isnan(rat[4:]).all()
    # a tie: up == |down| -> direction 0, ratio 0.5; no movement at all: direction 0, ratio undefined
    tie = mk([1, np.e, np.e], [1, 1 / np.e, 1 / np.e], [1, 1, 1])
    d2, *_ = run("dominant_excursion", tie, 2)
    r2, *_ = run("excursion_ratio", tie, 2)
    assert d2[0, 0] == 0 and np.isclose(r2[0], 0.5) and np.isclose(d2[0, 1], 1.0)
    flat, *_ = run("dominant_excursion", mk([10] * 3, [10] * 3, [10] * 3), 2)
    r, *_ = run("excursion_ratio", mk([10] * 3, [10] * 3, [10] * 3), 2)
    assert flat[0].tolist() == [0.0, 0.0] and np.isnan(r[0])


def test_targets_use_exactly_the_future_bars():
    rng = np.random.default_rng(0)
    base = 100 + np.cumsum(rng.normal(size=40))
    high, low = base + 1, base - 1
    t = 20
    for name in ("close_return", "excursions", "dominant_excursion", "excursion_ratio"):
        ref, *_ = run(name, mk(high, low, base))
        ref_t = np.atleast_1d(ref[t])

        def changed(which, idx, delta=3.0, name=name, ref_t=ref_t):
            h, lo, c = high.copy(), low.copy(), base.copy()
            {"high": h, "low": lo, "close": c}[which][idx] += delta
            out, *_ = run(name, mk(h, lo, c))
            return not np.allclose(np.atleast_1d(out[t]), ref_t, equal_nan=True)

        assert not any(changed(w, i) for w in ("high", "low", "close") for i in range(0, t))   # the past: no effect
        assert not any(changed(w, i) for w in ("high", "low", "close") for i in range(t + HZ + 1, 40))  # beyond: none
        assert changed("close", t)                                                             # the entry close
        if name != "close_return":
            assert not changed("high", t, 0.5) and not changed("low", t, -0.5)     # the anchor's own range: none
        assert changed("close", t + HZ) == (name in ("close_return", "excursions"))   # the target close


@pytest.fixture(scope="module")
def view(tmp_path_factory):
    d = tmp_path_factory.mktemp("tg") / "s"
    build_store(StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"),
                              out=str(d), workers=1))
    return FrameView(open_store(d), "1h")


def test_close_return_matches_the_return_target_mode(view):
    """exp(close_return) - 1 equals data.targets' "return" mode for close (the last-candle record) to 1e-9."""
    name = "P1USDT"
    a, b = view.span(name)
    bars = Bars(name, "1h", view.bars(name), H)
    y, *_ = run("close_return", bars)
    n = b - a
    high, low, close = (np.asarray(view.bars(name)[c], float) for c in ("high", "low", "close"))
    end = np.arange(n - HZ)
    last = np.zeros((len(end), len(LAST_COLUMNS)))
    last[:, 0], last[:, 1], last[:, 2] = high[end], low[end], close[end]
    last[:, 4] = close[end + HZ]
    last[:, 5], last[:, 6] = _future(low, end, HZ, np.min), _future(high, end, HZ, np.max)
    P = legacy.price_columns(last, None)
    old = legacy.TARGET_RAW["return"](P, "close", "abs_return")
    assert np.allclose(np.expm1(y[:n - HZ]), old, rtol=0, atol=1e-9) and np.isnan(y[n - HZ:]).all()
    ex, *_ = run("excursions", bars)
    assert np.allclose(np.log(P["future_high_max"] / P["last_close"]), ex[:n - HZ, 0], atol=1e-12)
    assert np.allclose(np.log(P["future_low_min"] / P["last_close"]), ex[:n - HZ, 1], atol=1e-12)


def test_target_report(view):
    roles = {"train": {"start": "2025-01-01", "end": "2025-01-10"}, "val": {"start": "2025-01-10",
                                                                           "end": "2025-02-01"}}
    ix = build_index(view, IndexSettings(window=6, horizon=HZ, frame="1h", roles=roles))
    values = np.full(view.n, np.nan)
    for name in view.coins:
        a, b = view.span(name)
        values[a:b] = run("close_return", Bars(name, "1h", view.bars(name), H))[0]
    rep = target_report(view, ix, values)
    assert set(rep) == {"train", "val"}
    for role, r in rep.items():
        y = values[ix.anchor[ix.roles[role]]]
        assert r["n"] == len(y) and r["n_nan"] == 0
        assert np.isclose(r["mean"], y.mean()) and np.isclose(r["std"], y.std())
        assert np.isclose(r["always_up_accuracy"], (y > 0).mean()) and np.isclose(r["up"] + r["down"], 1.0)
        assert r["best_constant_accuracy"] >= max(r["always_up_accuracy"], 1 - r["always_up_accuracy"]) - 1e-12
        assert np.isclose(r["zero_forecast_mae"], np.abs(y).mean())
        assert r["mean_forecast_mae"] <= r["zero_forecast_rmse"] + 1e-12
    with pytest.raises(ValueError, match="1-D"):
        target_report(view, ix, values[:-1])
    empty = target_report(view, ix.select([]), values)
    assert empty == {}
