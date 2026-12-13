"""Sample index rules on a synthetic 2-coin store (1h frame, 480 bars per coin, 2025-01-01 .. 2025-01-20)."""

import shutil

import numpy as np
import pytest

from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.index import IndexSettings, build_index, filter_key, to_ms
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.settings import StoreSettings

H = 3_600_000
W, HZ = 6, 3          # window, horizon: span 6, default embargo 9 bars
ROLES = {"train": {"start": "2025-01-01", "end": "2025-01-10"}, "val": {"start": "2025-01-10", "end": "2025-01-15"},
         "test": {"start": "2025-01-15", "end": "2025-02-01"}}
ALL = {"all": {"start": "2025-01-01", "end": "2025-02-01"}}


def make(path, **kw):
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"), out=str(path),
                      workers=1, **kw)
    build_store(s)
    return path


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory):
    return make(tmp_path_factory.mktemp("idx") / "s")


@pytest.fixture
def store(base_dir):
    return open_store(base_dir)


def cfg(roles=None, **kw) -> IndexSettings:
    return IndexSettings(window=W, horizon=HZ, frame="1h", roles=ROLES if roles is None else roles, **kw)


def edit_qc(base_dir, tmp_path, check, rows):
    """A copy of the store whose qc `check` is True at the given BASE rows only."""
    d = tmp_path / "copy"
    shutil.copytree(base_dir, d)
    m = np.zeros(len(np.load(d / "qc" / f"{check}.npy")), dtype=bool)
    m[list(rows)] = True
    np.save(d / "qc" / f"{check}.npy", m)
    return open_store(d)


def rows_of(ix, role=None):
    pos = np.arange(len(ix)) if role is None else ix.roles[role]
    return ix.anchor[pos]


def test_basic_layout_and_roles(store):
    v = FrameView(store, "1h")
    ix = build_index(store, cfg())
    assert np.array_equal(ix.time, v.close_ts[ix.anchor]) and np.array_equal(ix.coin, v.coin[ix.anchor])
    assert (np.diff(ix.anchor) > 0).all()
    seen = np.concatenate([ix.roles[k] for k in ROLES])
    assert len(np.unique(seen)) == len(seen) == len(ix)          # every sample has exactly one role
    for k, r in ROLES.items():
        t = ix.time[ix.roles[k]]
        assert len(t) and (t >= to_ms(r["start"])).all() and (t < to_ms(r["end"])).all()


def test_coin_edges_and_horizon_at_coin_end(store):
    v = FrameView(store, "1h")
    ix = build_index(store, cfg(ALL))
    for c, name in enumerate(v.coins):
        a, b = v.span(name)
        rows = ix.anchor[ix.coin == c]
        assert rows.min() == a + W - 1                           # the window starts at the coin's first bar
        assert rows.max() == b - 1 - HZ                          # the target ends on the coin's last bar
        assert len(rows) == (b - a) - (W - 1) - HZ


def test_stride_offset_per_role_and_grid(store):
    v = FrameView(store, "1h")
    roles = {"train": {**ROLES["train"], "stride": 4, "offset": 1}, "val": {**ROLES["val"], "stride": 6},
             "test": ROLES["test"]}
    ix = build_index(store, cfg(roles))
    g = lambda role: (v.ts[rows_of(ix, role)] // H)             # noqa: E731  grid index counted from the epoch
    assert (g("train") % 4 == 1).all() and (g("val") % 6 == 0).all() and len(ix.roles["test"]) > 0
    # the offsets of one stride partition the stride-1 samples of the role
    parts = [build_index(store, cfg({"train": {**ROLES["train"], "stride": 4, "offset": o}})) for o in range(4)]
    full = build_index(store, cfg({"train": ROLES["train"]}))
    assert np.array_equal(np.sort(np.concatenate([p.anchor for p in parts])), full.anchor)
    # a later grid anchor shifts the phase by whole bars
    shifted = build_index(store, cfg({"train": {**ROLES["train"], "stride": 4, "offset": 0}},
                                     grid_anchor="1970-01-01T01:00"))
    assert (((v.ts[shifted.anchor] - to_ms("1970-01-01T01:00")) // H) % 4 == 0).all()


def test_embargo_default_explicit_and_none(store):
    end = to_ms(ROLES["train"]["end"])
    def first(role, **kw):
        ix = build_index(store, cfg(**kw))
        return ix.time[ix.roles[role]].min()

    assert cfg().embargo_bars == W + HZ == 9
    assert first("val") == end + 9 * H                            # default: max(window, stats) + horizon bars
    assert first("val", embargo=0) == end                         # no purge: the role starts at its own start
    assert first("val", embargo=20) == end + 20 * H
    assert cfg(stats_bars=24).embargo_bars == 24 + HZ
    assert first("train") == to_ms(ROLES["train"]["start"]) + (W - 1) * H + H   # train is never purged
    assert first("test") == to_ms(ROLES["val"]["end"]) + 9 * H    # test follows val the same way


def test_no_leak_between_roles(store):
    """A train sample's target bars never reach into a val sample's window (the point of the embargo)."""
    ix = build_index(store, cfg())
    for early, late in (("train", "val"), ("val", "test")):
        e, l_ = rows_of(ix, early), rows_of(ix, late)
        same = ix.coin[ix.roles[early]][:, None] == ix.coin[ix.roles[late]][None, :]
        last_target = (e + HZ)[:, None]
        first_window = (l_ - W + 1)[None, :]
        assert not (same & (last_target >= first_window)).any()


def test_time_seal(tmp_path):
    seal = "2025-01-10T00:00:00+00:00"
    st = open_store(make(tmp_path / "sealed", time_seal=seal))
    v = FrameView(st, "1h")
    ix = build_index(st, cfg(ALL))
    assert (v.ts[ix.anchor + HZ] < to_ms(seal)).all()             # the last target bar opens before the seal
    for c in range(2):
        last = ix.anchor[ix.coin == c].max()
        assert v.ts[last + HZ] == to_ms(seal) - H                 # and the seal cuts exactly there


def test_stale_bar_drops_exactly_touching_anchors(base_dir, tmp_path):
    ref = build_index(open_store(base_dir), cfg(ALL))
    st = edit_qc(base_dir, tmp_path, "stale", [4 * 50 + 2])       # 1h row 50 of P1USDT (base 15m row 202)
    ix = build_index(st, cfg(ALL))
    dropped = np.setdiff1d(ref.anchor, ix.anchor)
    assert np.array_equal(dropped, np.arange(50 - HZ, 50 + W))    # a-5 <= 50 <= a+3  <=>  47 <= a <= 55
    assert np.array_equal(np.setdiff1d(ix.anchor, ref.anchor), [])
    # a check outside qc_skip is ignored
    ix2 = build_index(st, cfg(ALL, qc_skip=("bad_ohlc",)))
    assert np.array_equal(ix2.anchor, ref.anchor)


def test_gap_free(base_dir, tmp_path):
    ref = build_index(open_store(base_dir), cfg(ALL))
    st = edit_qc(base_dir, tmp_path, "after_gap", [4 * 25])       # the 1h bar 25 follows a hole
    ix = build_index(st, cfg(ALL))
    # span [a-5, a+3] holds bar 25 as a non-first row: 22 <= a <= 29; a = 30 starts AT the gap bar and stays
    assert np.array_equal(np.setdiff1d(ref.anchor, ix.anchor), np.arange(25 - HZ, 25 + W - 1))
    assert 30 in ix.anchor
    assert np.array_equal(build_index(st, cfg(ALL, gap_free=False)).anchor, ref.anchor)


def test_filters_and_key_validation(store):
    v = FrameView(store, "1h")
    spec = {"name": "liquid", "params": {"x": 1}}
    allow = np.ones(v.n, dtype=bool)
    allow[100:200] = False
    ref = build_index(store, cfg(ALL))
    ix = build_index(store, cfg(ALL, filters=(spec,)), {filter_key(spec): allow})
    assert np.array_equal(np.setdiff1d(ref.anchor, ix.anchor), np.intersect1d(ref.anchor, np.arange(100, 200)))
    with pytest.raises(ValueError, match="missing"):
        build_index(store, cfg(ALL, filters=(spec,)))
    with pytest.raises(ValueError, match="unexpected"):
        build_index(store, cfg(ALL), {"nope": allow})
    with pytest.raises(ValueError, match="bool array"):
        build_index(store, cfg(ALL, filters=(spec,)), {filter_key(spec): allow[:-1]})


def test_warmup_and_coin_subset(store):
    v = FrameView(store, "1h")
    ix = build_index(store, cfg(ALL), warmup=10)
    for c, name in enumerate(v.coins):
        assert ix.anchor[ix.coin == c].min() == v.span(name)[0] + W - 1 + 10
    sub = build_index(store, cfg(ALL, coins=("P2USDT",)))
    assert (sub.coin == 1).all() and len(sub) == (ix.coin == 1).sum() + 10
    with pytest.raises(KeyError):
        build_index(store, cfg(ALL, coins=("NOPE",)))


def test_stats_bars_widen_the_span(store):
    ix = build_index(store, cfg(ALL, stats_bars=20))
    assert ix.anchor[ix.coin == 0].min() == 19                    # max(window, stats_bars) bars before the anchor


def test_matches_a_per_sample_reference(base_dir, tmp_path):
    """The vectorised rules equal a plain loop on random qc marks."""
    rng = np.random.default_rng(3)
    st = edit_qc(base_dir, tmp_path, "stale", rng.choice(1920, 25, replace=False))
    v = FrameView(st, "1h")
    gap = np.zeros(v.n, dtype=bool)
    gap[rng.choice(v.n, 10, replace=False)] = True
    skip = v.qc("stale") | v.qc("bad_ohlc") | v.qc("bad_volume") | v.qc("off_grid")
    got = build_index(st, cfg(ALL), warmup=2)
    want = []
    for name in v.coins:
        a, b = v.span(name)
        for r in range(a, b):
            lo, hi = r - W + 1, r + HZ
            if lo >= a + 2 and hi < b and not skip[lo:hi + 1].any() and not v.qc("after_gap")[lo + 1:hi + 1].any():
                want.append(r)
    assert np.array_equal(got.anchor, want)


def test_settings_are_strict(tmp_path):
    with pytest.raises(ValueError, match="unknown key"):
        IndexSettings.from_dict({"window": 6, "horizon": 3, "roles": ROLES, "windw": 1})
    with pytest.raises(ValueError, match="offset"):
        cfg({"train": {**ROLES["train"], "stride": 2, "offset": 2}})
    with pytest.raises(ValueError, match="before end"):
        cfg({"train": {"start": "2025-02-01", "end": "2025-01-01"}})
    with pytest.raises(ValueError, match="keys must be"):
        cfg({"train": {"start": "2025-01-01"}})
    with pytest.raises(ValueError, match="horizon"):
        IndexSettings(window=6, horizon=0, roles=ROLES)
    s = cfg(embargo=None, filters=({"name": "a"},), coins=("P1USDT",))
    assert IndexSettings.from_dict(s.to_dict()) == s
    with pytest.raises(ValueError, match="frame"):
        build_index(_view(tmp_path), IndexSettings(window=6, horizon=3, roles=ROLES, frame="4h"))


def _view(tmp_path):
    return FrameView(open_store(make(tmp_path / "x")), "1h")
