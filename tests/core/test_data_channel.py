"""core/data_channel.py: spec fingerprint, SampleIndex validation / roles / shards, stack and check_channel."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from nig_timenet_torch.core.data_channel import Batch, ChannelSpec, DataChannel, SampleIndex, check_channel, stack

SPEC = ChannelSpec(inputs=["a", "b"], window=3, label_keys=["y1"], timeframes=["1h"], extra=["e"],
                   normalizer="n", store_fingerprint="s")


def test_spec_fingerprint_stable_and_sensitive():
    assert SPEC.inputs == ("a", "b") and SPEC.fingerprint() == dataclasses.replace(SPEC).fingerprint()
    assert len(SPEC.fingerprint()) == 64
    changes = dict(inputs=("a",), window=4, label_keys=("z",), timeframes=("4h",), extra=(), normalizer="m",
                   store_fingerprint="t")
    assert set(changes) == {f.name for f in dataclasses.fields(SPEC)}
    for k, v in changes.items():
        assert dataclasses.replace(SPEC, **{k: v}).fingerprint() != SPEC.fingerprint(), k


def make_index(n=12, coins=3):
    t = np.arange(n) // coins
    c = np.arange(n) % coins
    return SampleIndex(np.arange(n) + 100, c, t * 10, {"train": np.arange(0, 6), "val": np.arange(6, n)})


def test_index_validation():
    with pytest.raises(ValueError, match="1-D"):
        SampleIndex(np.zeros((2, 2)), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="length"):
        SampleIndex(np.zeros(2), np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="outside"):
        SampleIndex(np.zeros(2), np.zeros(2), np.zeros(2), {"r": np.array([2])})
    ix = SampleIndex([1, 2], [0, 1], [5, 6])
    assert (ix.anchor.dtype, ix.coin.dtype, ix.time.dtype) == (np.int64, np.int32, np.int64) and len(ix) == 2


def test_role_and_select():
    ix = make_index()
    tr = ix.role("train")
    assert len(tr) == 6 and tr.roles == {} and np.array_equal(tr.anchor, ix.anchor[:6])
    assert np.array_equal(ix.select([3, 1]).anchor, [103, 101])
    with pytest.raises(KeyError, match="train"):
        ix.role("nope")


@pytest.mark.parametrize("by", ["phase", "coin", "time"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_shards_disjoint_covering_deterministic(by, n):
    rng = np.random.default_rng(1)
    ix = SampleIndex(np.arange(40), rng.integers(0, 4, 40), rng.integers(0, 9, 40))
    a, b = ix.shard(n, by), ix.shard(n, by)
    assert len(a) == n
    allv = np.concatenate([s.anchor for s in a])
    assert sorted(allv) == list(range(40))
    assert all(np.array_equal(x.anchor, y.anchor) for x, y in zip(a, b, strict=True))


def test_shard_errors():
    ix = make_index()
    with pytest.raises(ValueError, match="unknown shard"):
        ix.shard(2, "x")
    with pytest.raises(ValueError, match=">= 1"):
        ix.shard(0)


def test_phase_alternates_within_coin():
    ix = SampleIndex(np.arange(8), np.zeros(8), np.array([7, 6, 5, 4, 3, 2, 1, 0]))   # unsorted times
    s0, s1 = ix.shard(2, "phase")
    assert sorted(s0.time) == [0, 2, 4, 6] and sorted(s1.time) == [1, 3, 5, 7]


def test_coin_shards_hold_whole_coins_and_time_shards_are_contiguous():
    ix = make_index(24, 4)
    sh = ix.shard(2, "coin")
    assert set(sh[0].coin) == {0, 2} and set(sh[1].coin) == {1, 3}
    ts = ix.shard(3, "time")
    spans = [(s.time.min(), s.time.max()) for s in ts]
    assert all(spans[i][1] < spans[i + 1][0] for i in range(2))
    assert [len(np.unique(s.time)) for s in ts] == [2, 2, 2]


def _batch(n=2, k=1.0):
    return Batch(torch.full((n, 3, 2), k), {"y1": torch.zeros(n)},
                 {"anchor": torch.arange(n), "coin": torch.zeros(n), "time": torch.zeros(n)})


def test_stack():
    s = stack([_batch(), _batch(k=2.0)])
    assert s.x.shape == (2, 2, 3, 2) and s.y["y1"].shape == (2, 2) and s.meta["anchor"].shape == (2, 2)
    with pytest.raises(ValueError, match="shapes"):
        stack([_batch(2), _batch(3)])
    odd = dataclasses.replace(_batch(), extra={"e": torch.zeros(2)})
    with pytest.raises(ValueError, match="extra keys"):
        stack([_batch(), odd])
    with pytest.raises(ValueError, match="no batches"):
        stack([])


class Tiny:
    def __init__(self, **over):
        self.spec = SPEC
        self.over = over
        self.ix = make_index()

    def index(self):
        return self.ix

    def fit(self, train):
        return {"n": len(train)}

    def batch(self, ix, device="cpu"):
        ix = np.asarray(ix)
        n = len(ix)
        b = Batch(torch.ones(n, 3, 2), {"y1": torch.zeros(n)},
                  {"anchor": torch.as_tensor(self.ix.anchor[ix]), "coin": torch.as_tensor(self.ix.coin[ix]),
                   "time": torch.as_tensor(self.ix.time[ix])}, {"e": torch.zeros(n)})
        return self.over.get("tweak", lambda b: b)(b)


def test_conforming_channel():
    assert isinstance(Tiny(), DataChannel)
    assert check_channel(Tiny()) == []


def _problems(tweak):
    return check_channel(Tiny(tweak=tweak))


def test_every_problem_is_reported():
    r = dataclasses.replace
    assert any("x must be float32" in p for p in _problems(lambda b: r(b, x=b.x.double())))
    assert any("x must be float32" in p for p in _problems(lambda b: r(b, x=b.x[:, :2])))
    assert any("label_keys" in p for p in _problems(lambda b: r(b, y={"other": b.y["y1"]})))
    assert any("y['y1']" in p for p in _problems(lambda b: r(b, y={"y1": b.y["y1"].double()})))
    assert any("meta lacks" in p for p in _problems(lambda b: r(b, meta={"anchor": b.meta["anchor"]})))
    shifted = lambda b: r(b, meta={**b.meta, "anchor": b.meta["anchor"] + 1})  # noqa: E731
    assert any("differs from index" in p for p in _problems(shifted))
    assert any("not declared" in p for p in _problems(lambda b: r(b, extra={"zz": b.extra["e"]})))
    assert any("meta['coin']" in p for p in _problems(lambda b: r(b, meta={**b.meta, "coin": b.meta["coin"][:1]})))


def test_nondeterministic_empty_and_bad_fit_and_members():
    calls = iter(range(100))
    assert any("not deterministic" in p for p in _problems(lambda b: r_x(b, next(calls))))
    ch = Tiny()
    ch.ix = SampleIndex([], [], [])
    assert check_channel(ch) == ["index() is empty"]
    ch = Tiny()
    ch.fit = lambda train: {"x": object()}
    assert any("fit()" in p for p in check_channel(ch))
    assert "missing protocol members" in check_channel(object())[0]
    json.dumps(check_channel(Tiny()))


def r_x(b, k):
    return dataclasses.replace(b, x=b.x + k)
