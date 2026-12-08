"""Shared setup of the modular-model tests: a tiny fitted model and random data."""

import torch

from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.scalers import fit_scalers

T, F = 16, 18
TARGETS = ("high", "low", "close")


def data(n: int = 32, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, T, F, generator=g)
    y = {}
    for t in TARGETS:
        y[f"y_{t}_reg"] = torch.randn(n, generator=g) * 0.02
        y[f"y_{t}_class"] = (torch.rand(n, generator=g) > 0.5).float()
    return x, y


def fitted(*preset: str, **kw):
    """(model, x, y): ``build_modular(T, F, preset=preset)`` with the train-fitted state set, in train mode."""
    torch.manual_seed(0)
    model = build_modular(T, F, preset=preset, **kw)
    x, y = data()
    fit_scalers(model, x, y)
    return model, x, y


def grads_of(model, loss, prefixes):
    params = {n: p for n, p in model.named_parameters() if n.split(".")[0] in prefixes}
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    return {n: (torch.zeros_like(params[n]) if g is None else g) for n, g in zip(params, grads, strict=True)}


def loss_of(model, x, suffixes):
    out = model(x)
    return sum(out[head_spec("nig_regression", t).output_keys[k]].sum() for t in TARGETS for k in suffixes)
