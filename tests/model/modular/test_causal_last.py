"""trunk.causal / trunk.readout (owner 2026-12-17): causal attention (a token sees only itself and the earlier
tokens) and the last token alone as the trunk's output (no readout layer); the defaults are today's trunk."""

import pytest
import torch

from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.settings import TrunkSettings
from nig_timenet_torch.model.modular.trunks import SequenceTrunk, _Blocks
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, T, data


def test_causal_blocks_keep_earlier_tokens_blind_to_later_ones():
    torch.manual_seed(0)
    blocks = _Blocks(TrunkSettings(causal=True, dropout=0.0), 16).eval()
    a = torch.randn(3, 6, 16)
    b = a.clone()
    b[:, 4:] = torch.randn(3, 2, 16)                 # change only the last two tokens
    with torch.no_grad():
        za, zb = blocks(a), blocks(b)
    assert torch.allclose(za[:, :4], zb[:, :4], atol=1e-6)
    assert not torch.allclose(za[:, 4:], zb[:, 4:])
    full = _Blocks(TrunkSettings(causal=False, dropout=0.0), 16).eval()
    full.load_state_dict(blocks.state_dict())
    with torch.no_grad():
        assert not torch.allclose(full(a)[:, :4], full(b)[:, :4])   # without the mask the earlier tokens see them


def test_last_readout_is_the_normed_last_token_without_a_layer():
    torch.manual_seed(0)
    trunk = SequenceTrunk(_Blocks(TrunkSettings(dropout=0.0), 16), 16, "last").eval()
    assert not hasattr(trunk, "readout")
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        assert torch.equal(trunk(x), trunk.norm(trunk.encoder(x))[:, -1])


def test_defaults_are_todays_trunk_and_the_preset_builds_and_runs():
    torch.manual_seed(0)
    a = build_modular(T, F, preset=("tiny",))
    torch.manual_seed(0)
    b = build_modular(T, F, preset=("tiny",), overrides={"trunk.readout": "last_mean", "trunk.causal": False})
    assert all(torch.equal(v.nan_to_num(-1.0), b.state_dict()[k].nan_to_num(-1.0)) for k, v in a.state_dict().items())
    m = build_modular(T, F, preset=("tiny", "causal_last"))
    x, y = data()
    fit_scalers(m, x, y)
    out = m.eval()(x)
    assert all(torch.isfinite(v).all() for v in out.values())
    assert not any("trunk.readout" in k for k in m.state_dict())


def test_refused_combinations():
    with pytest.raises(ValueError, match="readout"):
        TrunkSettings(readout="mean")
    with pytest.raises(ValueError, match="causal"):
        build_modular(T, F, preset=("tiny",), overrides={"trunk.kind": "gru", "trunk.causal": True})
