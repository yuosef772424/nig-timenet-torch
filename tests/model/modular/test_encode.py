"""Modular model: the stem's bin encoder (``stem.encode`` "ple" / "slot"; P2-3, docs/plans/2026-12-11-priorities.md)."""

import pytest
import torch

from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.settings import StemSettings
from nig_timenet_torch.model.modular.stems import BinEncoder
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, T, data, fitted

MU = head_spec("nig_regression", "close").output_keys["mu"]


class _Bare(torch.nn.Module):          # a stem stand-in: no scaler, no cross input
    input_scaler = None
    cross_input = None


def _encoder(mode, bins=4):
    enc = BinEncoder(_Bare(), 1, bins, mode)
    enc.edges.copy_(torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]]))
    return enc


def test_ple_is_cumulative_and_extends_beyond_the_edges():
    enc = _encoder("ple")
    x = torch.tensor([-1.0, 0.5, 2.25, 5.0]).reshape(4, 1, 1)
    out = enc(x).reshape(4, 4)
    assert torch.allclose(out, torch.tensor([[-1.0, 0, 0, 0], [0.5, 0, 0, 0], [1, 1, 0.25, 0], [1, 1, 1, 2.0]]))


def test_ple_is_continuous_at_an_edge():
    enc = _encoder("ple")
    a, b = enc(torch.tensor(2.0 - 1e-6).reshape(1, 1, 1)), enc(torch.tensor(2.0 + 1e-6).reshape(1, 1, 1))
    assert torch.allclose(a, b, atol=1e-5)


def test_slot_puts_the_value_in_its_bin_only():
    enc = _encoder("slot")
    x = torch.tensor([-1.0, 0.5, 2.25, 5.0]).reshape(4, 1, 1)
    out = enc(x).reshape(4, 4)
    assert torch.allclose(out, torch.tensor([[-1.0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0, 2.25, 0], [0, 0, 0, 5.0]]))


def test_slot_scatter_equals_the_one_hot_form_on_many_bins():
    torch.manual_seed(0)
    enc = BinEncoder(_Bare(), 3, 1000, "slot")
    enc.edges.copy_(torch.sort(torch.randn(3, 1001), dim=1).values)
    x = torch.randn(5, 7, 3) * 2
    slot = (x[..., None] > enc.edges[:, 1:-1]).sum(-1)
    ref = (torch.nn.functional.one_hot(slot, 1000).to(x.dtype) * x[..., None]).flatten(-2)
    assert torch.equal(enc(x), ref)


@pytest.mark.parametrize("kind", ["patch_linear", "linear"])
def test_slot_embedding_bag_equals_the_dense_stem(kind):
    model, x, _ = fitted("tiny", overrides={"stem.encode": "slot", "stem.encode_bins": 50, "stem.kind": kind})
    stem = model.stem
    stem.eval()
    fast = stem(x)
    z = stem.scale(x)
    if stem.cross_input is not None:
        z = stem.cross_input(z, None)
    dense = stem.drop(stem.embed(stem.tokens(stem.encoder(z))) + stem.pos)
    assert torch.allclose(fast, dense, atol=1e-5)
    g1 = torch.autograd.grad(fast.square().sum(), stem.embed.weight)[0]
    g2 = torch.autograd.grad(dense.square().sum(), stem.embed.weight)[0]
    assert torch.allclose(g1, g2, atol=1e-4)


def test_unfitted_encoder_raises():
    enc = BinEncoder(_Bare(), 1, 4, "ple")
    with pytest.raises(RuntimeError, match="not fitted"):
        enc(torch.zeros(1, 1, 1))


@pytest.mark.parametrize("mode", ["ple", "slot"])
def test_fit_sets_quantile_edges_and_the_model_trains(mode):
    model, x, y = fitted("tiny", overrides={"stem.encode": mode, "stem.encode_bins": 6})
    edges = model.stem.encoder.edges
    assert edges.shape == (F, 7) and bool(torch.isfinite(edges).all())
    assert bool((edges[:, 1:] >= edges[:, :-1]).all())
    z = model.stem.input_scaler(x).reshape(-1, F)
    assert torch.allclose(edges[:, 0], z.min(0).values) and torch.allclose(edges[:, -1], z.max(0).values)
    out = model(x)
    sum(v.float().mean() for v in out.values()).backward()
    assert model.stem.embed.weight.grad is not None
    assert model.stem.embed.weight.shape[1] == model.stem.patch_len * F * 6


def test_relative_then_encode_fits_on_whole_timestamps():
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny", "relative"), overrides={"stem.encode": "ple", "stem.encode_bins": 4})
    x, y = data(64)
    groups = torch.arange(64) // 4
    state = fit_scalers(model, x, y, groups=groups)
    assert model.stem.encoder.edges.shape == (4 * F, 5)
    assert state["stem.encoder"]["rows"] == 64
    gx = torch.cat([x, groups.float()[:, None, None].expand(-1, T, 1)], dim=-1)
    assert torch.isfinite(model(gx)[MU]).all()


def test_the_encoder_state_is_saved_and_loaded():
    model, x, _ = fitted("tiny", overrides={"stem.encode": "ple"})
    model.eval()
    other = build_modular(T, F, preset="tiny", overrides={"stem.encode": "ple"})
    other.load_state_dict(model.state_dict())
    other.eval()
    assert torch.allclose(other(x)[MU], model(x)[MU])


def test_settings_refuse_an_unknown_encoding_and_too_few_bins():
    with pytest.raises(ValueError, match="encode"):
        StemSettings(encode="onehot")
    with pytest.raises(ValueError, match="encode_bins"):
        StemSettings(encode="ple", encode_bins=1)


def test_default_stem_has_no_encoder():
    model, _, _ = fitted("tiny")
    assert model.stem.encoder is None


@pytest.mark.parametrize("scaler", ["window_std", "window_rms"])
def test_window_scalers_need_no_fit_and_carry_the_encoder(scaler):
    model, x, _ = fitted("tiny", overrides={"stem.input_scaler": scaler, "stem.encode": "ple", "stem.encode_bins": 4})
    z = model.stem.input_scaler(x)
    if scaler == "window_std":
        assert torch.allclose(z.mean(1), torch.zeros(len(x), F), atol=1e-5)
    else:
        assert torch.allclose(z.square().mean(1), torch.ones(len(x), F), atol=1e-3)   # no bar reaches the clip here
    assert torch.isfinite(model.stem.encoder.edges).all()
    assert torch.allclose(model.stem.input_scaler(x * 3.0), z, atol=1e-5)    # scale-free per window
    assert torch.isfinite(model(x)[MU]).all()


@pytest.mark.parametrize("extra", [("window_std",), ("window_std", "window_rms")])
def test_input_extra_sets_window_copies_beside_the_scaled_input(extra):
    """owner 2026-12-11 (after Round WSTD7): add the per-window shape, keep the year-anchored state."""
    model, x, _ = fitted("tiny", overrides={"stem.input_extra": list(extra)})
    z = model.stem.scale(x)
    assert z.shape == (len(x), T, F * (1 + len(extra)))
    assert torch.allclose(z[..., :F], model.stem.input_scaler(x))           # the train-fitted channels stay first
    w = (x - x.mean(1, keepdim=True)) / (x.std(1, unbiased=False, keepdim=True) + 1e-8)
    assert torch.allclose(z[..., F:2 * F], w.clamp(-5, 5), atol=1e-5)       # window_std of the RAW window
    assert model.stem.embed.weight.shape[1] == model.stem.patch_len * F * (1 + len(extra))
    out = model(x)
    sum(v.float().mean() for v in out.values()).backward()
    assert model.stem.embed.weight.grad is not None


def test_input_extra_goes_through_the_relative_cross_input_and_the_tail():
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny", "relative"), overrides={"stem.input_extra": ["window_rms"],
                                                                        "stem.tail_bars": 2})
    x, y = data(32)
    groups = torch.arange(32) // 4
    fit_scalers(model, x, y, groups=groups)
    gx = torch.cat([x, groups.float()[:, None, None].expand(-1, T, 1)], dim=-1)
    assert torch.isfinite(model(gx)[MU]).all()


def test_default_stem_has_no_input_extra_and_settings_refuse_bad_names():
    model, _, _ = fitted("tiny")
    assert len(model.stem.extras) == 0 and not any("extras" in k for k in model.state_dict())
    with pytest.raises(ValueError, match="input_extra"):
        StemSettings(input_extra=("train_std",))
    with pytest.raises(ValueError, match="input_extra"):
        StemSettings(input_extra=("window_std", "window_std"))
