"""StoreChannel / SavedChannel / explain / store-batches on a synthetic 2-coin store (1h frame)."""

import json
import shutil

import numpy as np
import pytest
import torch

from nig_timenet_torch.core.data_channel import SampleIndex, check_channel
from nig_timenet_torch.data.cli import main
from nig_timenet_torch.data.store import column_engine as eng
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.channel import (
    ChannelSettings,
    SavedChannel,
    StoreChannel,
    explain,
    positions_of,
    save_batches,
)
from nig_timenet_torch.data.store.columns import COLUMNS
from nig_timenet_torch.data.store.normalize import apply_normalizer
from nig_timenet_torch.data.store.settings import StoreSettings

W, S, HZ = 8, 12, 3
ROLES = {"train": {"start": "2025-01-01", "end": "2025-01-12"}, "val": {"start": "2025-01-12", "end": "2025-01-16"},
         "test": {"start": "2025-01-16", "end": "2025-02-01"}}
INPUTS = ({"name": "log_moves"}, {"name": "log_volume"}, {"name": "indicator", "params": {"name": "rsi", "value": 14}})
TARGETS = ({"name": "close_return", "params": {"horizon": HZ}}, {"name": "excursions", "params": {"horizon": HZ}})
SETTINGS = {"index": {"window": W, "horizon": HZ, "frame": "1h", "roles": ROLES, "stats_bars": S},
            "inputs": list(INPUTS), "targets": list(TARGETS), "normalizer": {"name": "window_scale"}}


def make(path):
    build_store(StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"),
                              out=str(path), workers=1))
    return path


@pytest.fixture(scope="module")
def raw_store(tmp_path_factory):
    return make(tmp_path_factory.mktemp("ch") / "raw")


@pytest.fixture(scope="module")
def channel(raw_store, tmp_path_factory):
    d = tmp_path_factory.mktemp("chc") / "s"
    shutil.copytree(raw_store, d)
    ch = StoreChannel(ChannelSettings.from_dict({**SETTINGS, "store": str(d)}), report=lambda s: None)
    ch.fit(ch.index().role("train"))
    return ch


def test_conformance_and_spec(channel, tmp_path):
    assert check_channel(channel) == []
    s = channel.spec
    assert s.inputs[:4] == ("o", "h", "l", "c") and s.window == W and s.timeframes == ("1h",)
    assert s.label_keys == ("close_return", "up", "down", "close") and s.extra == ("entry_price",)
    assert s.normalizer == "window_scale" and ":" in s.store_fingerprint
    saved = SavedChannel(save_batches(channel, channel.index().role("val"), tmp_path / "v"))
    assert check_channel(saved) == []


def test_batch_equals_a_hand_gather(channel):
    ix = channel.index()
    st = channel.settings
    cols = [np.asarray(v, dtype=np.float32) for sp in INPUTS for v in eng.load(channel.view, "1h", sp).values()]
    kinds = []
    for sp in INPUTS:
        comp, p = COLUMNS.resolve(sp)
        kinds += list(comp.decl["kinds"](p))
    pos = np.array([5, len(ix) - 3])
    b = channel.batch(pos)
    assert b.x.shape == (2, W, len(cols)) and b.x.dtype == torch.float32
    for i, q in enumerate(pos):
        a = int(ix.anchor[q])
        raw = torch.from_numpy(np.stack([c[a - S + 1:a + 1] for c in cols], axis=1))[None]
        want = apply_normalizer(raw, tuple(kinds), st.normalizer, channel.state)
        assert torch.equal(b.x[i], want[0])
    # targets at the anchors, raw close at the anchor
    tcols = {o: np.asarray(v, dtype=np.float32) for sp in TARGETS for o, v in eng.load(channel.view, "1h", sp).items()}
    for k in channel.spec.label_keys:
        assert np.array_equal(b.y[k].numpy(), tcols[k][ix.anchor[pos]])
    assert np.array_equal(b.extra["entry_price"].numpy(), channel.view.column("close")[ix.anchor[pos]])
    assert b.meta["time"].tolist() == ix.time[pos].tolist() and b.meta["coin"].tolist() == ix.coin[pos].tolist()


def test_fit_is_seeded_and_state_json(channel):
    f1, f2 = channel.fit(channel.index().role("train")), channel.fit(channel.index().role("train"))
    assert f1 == f2 and json.dumps(f1) and f1["normalizer"]["params"]["window"] == W
    with pytest.raises(ValueError, match="empty"):
        channel.fit(channel.index().select([]))


def test_settings_fill_and_mismatch():
    s = ChannelSettings.from_dict({**SETTINGS})
    assert s.normalizer["params"] == {"window": W, "stats_bars": S}
    with pytest.raises(ValueError, match="params.window"):
        ChannelSettings.from_dict({**SETTINGS, "normalizer": {"name": "window_scale", "params": {"window": 5}}})
    with pytest.raises(ValueError, match="device"):
        ChannelSettings.from_dict({**SETTINGS, "device": "tpu"})
    with pytest.raises(ValueError, match="unknown key"):
        ChannelSettings.from_dict({**SETTINGS, "oops": 1})
    assert ChannelSettings.from_dict(s.to_dict()) == s


def test_saved_equals_live(channel, tmp_path):
    ix = channel.index()
    for role in ("train", "test"):
        sub = ix.role(role)
        saved = SavedChannel(save_batches(channel, sub, tmp_path / role, batch_size=100))
        assert np.array_equal(saved.index().anchor, sub.anchor)
        pos = np.arange(len(sub))
        a, b = saved.batch(pos), channel.batch(positions_of(ix, sub))
        assert torch.equal(a.x, b.x) and a.x.dtype == torch.float32
        assert all(torch.equal(a.y[k], b.y[k]) for k in b.y)
        assert all(torch.equal(a.meta[k], b.meta[k]) for k in b.meta) and torch.equal(
            a.extra["entry_price"], b.extra["entry_price"])
        assert saved.spec == channel.spec and saved.fit(sub)["state"] == channel.state
    with pytest.raises(ValueError, match="not in the channel"):
        positions_of(ix, SampleIndex(ix.anchor[:1] + 10_000_000, ix.coin[:1], ix.time[:1]))


def test_shards_give_disjoint_batches(channel):
    ix = channel.index()
    shards = ix.shard(2, by="phase")
    seen = []
    for sh in shards:
        pos = positions_of(ix, sh)
        seen.append(set(channel.batch(pos).meta["anchor"].tolist()))
    assert not (seen[0] & seen[1]) and len(seen[0] | seen[1]) == len(ix)


def test_explain(channel):
    ix = channel.index()
    a = int(ix.anchor[10])
    e = explain(channel, a)
    assert e["coin"] in channel.view.coins and e["raw_window"].shape == (S, len(channel.inputs))
    assert e["normalized_window"].shape == (W, len(channel.inputs)) and set(e["targets"]) == set(channel.labels)
    assert e["entry_price"] == channel.view.column("close")[a] and e["time"].endswith("+00:00")
    with pytest.raises(KeyError):
        explain(channel, -5)


def test_no_leak_from_bars_after_the_anchor(raw_store, tmp_path):
    """Changing raw bars from 1h bar 450 of P1USDT on leaves x of every earlier anchor alone; y moves only for
    the anchors whose target bars reach the change."""
    cut = 450
    chans = []
    for name, edit in (("a", False), ("b", True)):
        d = tmp_path / name
        shutil.copytree(raw_store, d)
        if edit:
            for col in ("close", "high", "low", "open"):
                f = d / "raw" / "15m" / f"{col}.npy"
                m = np.load(f)
                m[4 * cut:480 * 4] *= 1.5          # P1USDT is the first coin: base rows 0 .. 1919
                np.save(f, m)
        chans.append(StoreChannel(ChannelSettings.from_dict({**SETTINGS, "store": str(d)}), report=lambda s: None))
    a, b = chans
    ia = a.index()
    assert np.array_equal(ia.anchor, b.index().anchor)
    p1 = np.flatnonzero((ia.coin == 0) & (ia.anchor < cut))
    ra, rb = a.batch(p1), b.batch(p1)
    assert torch.equal(ra.x, rb.x)                                      # x sees bars <= anchor only
    early = ia.anchor[p1] + HZ < cut
    assert torch.equal(ra.y["close_return"][early], rb.y["close_return"][early])
    assert (ra.y["close_return"][~early] != rb.y["close_return"][~early]).any()   # targets may move
    assert ra.extra["entry_price"][~early].shape == rb.extra["entry_price"][~early].shape


def test_store_batches_command(raw_store, tmp_path, capsys):
    d = tmp_path / "s"
    shutil.copytree(raw_store, d)
    f = tmp_path / "ch.json"
    f.write_text(json.dumps({k: v for k, v in SETTINGS.items()}))
    out = tmp_path / "out"
    assert main(["store-batches", "--store", str(d), "--channel", str(f), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "fitted on role train" in text and "role val: x (" in text
    for role in ROLES:
        saved = SavedChannel(out / role)
        assert len(saved.index()) > 0 and check_channel(saved) == []
    with pytest.raises(SystemExit):
        main(["store-batches", "--store", str(d)])
