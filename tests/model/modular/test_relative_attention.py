"""trunk.attention "relative_gqa" (owner 2026-12-20): the transformer trunk with RelativeGQAttention blocks
(relative-position bias, optional grouped K / V heads); the default is today's torch layer."""

import pytest
import torch

from nig_timenet_torch.model.layers import RelativeGQAttention
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.settings import TrunkSettings
from nig_timenet_torch.model.modular.trunks import RelativeBlock, _Blocks
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, T, data

REL = {"trunk.attention": "relative_gqa"}


def test_default_is_the_torch_layer_and_unchanged():
    torch.manual_seed(0)
    a = build_modular(T, F, preset=("tiny",))
    torch.manual_seed(0)
    b = build_modular(T, F, preset=("tiny",), overrides={"trunk.attention": "torch", "trunk.n_kv_heads": None})
    assert all(torch.equal(v.nan_to_num(-1.0), b.state_dict()[k].nan_to_num(-1.0)) for k, v in a.state_dict().items())
    assert not any("rel_bias" in k for k in a.state_dict())


def test_relative_trunk_builds_runs_and_has_the_relative_bias():
    torch.manual_seed(0)
    m = build_modular(T, F, preset=("tiny",), overrides={**REL, "trunk.n_kv_heads": 2})
    x, y = data()
    fit_scalers(m, x, y)
    out = m.eval()(x)
    assert all(torch.isfinite(v).all() for v in out.values())
    assert sum("rel_bias" in k for k in m.state_dict()) == 1          # tiny: one trunk layer
    attn = next(mod for mod in m.modules() if isinstance(mod, RelativeGQAttention))
    assert attn.hkv == 2 and attn.h == 4 and attn.rel_bias.shape == (33, 4)


def test_relative_bias_changes_the_output_by_distance_not_by_content():
    torch.manual_seed(0)
    block = RelativeBlock(TrunkSettings(dropout=0.0), 16).eval()
    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        base = block(x)
        block.attn.rel_bias.normal_()
        assert not torch.allclose(block(x), base)


def test_causal_relative_blocks_keep_earlier_tokens_blind_to_later_ones():
    torch.manual_seed(0)
    blocks = _Blocks(TrunkSettings(attention="relative_gqa", causal=True, dropout=0.0), 16).eval()
    a = torch.randn(3, 6, 16)
    b = a.clone()
    b[:, 4:] = torch.randn(3, 2, 16)
    with torch.no_grad():
        za, zb = blocks(a), blocks(b)
    assert torch.allclose(za[:, :4], zb[:, :4], atol=1e-6)
    assert not torch.allclose(za[:, 4:], zb[:, 4:])


def test_refused_combinations():
    with pytest.raises(ValueError, match="attention"):
        TrunkSettings(attention="flash")
    with pytest.raises(ValueError, match="n_kv_heads"):
        TrunkSettings(n_heads=4, n_kv_heads=3)
    with pytest.raises(ValueError, match="transformer"):
        build_modular(T, F, preset=("tiny",), overrides={"trunk.kind": "gru", **REL})
    with pytest.raises(ValueError, match="transformer"):
        build_modular(T, F, preset=("tiny",), overrides={"trunk.kind": "mlp", "trunk.n_kv_heads": 2})
