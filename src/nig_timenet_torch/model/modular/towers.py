"""Modular model towers

PURPOSE: Towers of the modular model: a small stack between the Flow entries it reads and a head group; the Tower
    wrapper concatenates its reads and applies grad_scale(trunk_grad) before its layers (the gradient routing table).
TAGS: tower, gradient routing, grad scale, trunk grad, mlp, identity, modular model
PITFALLS: trunk_grad scales the gradient into EVERY input the tower reads (0.0 = none reaches stem / trunk, the
    tower's own layers still learn); reads must be 2-D entries (B, width); an identity tower has no parameters.
"""

import torch
from torch import nn

from nig_timenet_torch.model.modular.bayes import bayes_mlp_body
from nig_timenet_torch.model.modular.registry import TOWERS
from nig_timenet_torch.model.modular.settings import BayesSettings, TowerSettings
from nig_timenet_torch.model.nig_layers import grad_scale

__all__ = ["Tower", "build_tower"]


class Tower(nn.Module):
    """concat(reads) -> grad_scale(trunk_grad) -> body."""

    def __init__(self, body: nn.Module, trunk_grad: float):
        super().__init__()
        self.body = body
        self.trunk_grad = float(trunk_grad)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.body(grad_scale(torch.cat(inputs, dim=-1), self.trunk_grad))


def build_tower(s: TowerSettings, in_width: int, bayes: BayesSettings) -> tuple[Tower, int]:
    """The registered body of ``s.kind`` inside a Tower; (module, out_width)."""
    body, width = TOWERS.get(s.kind)(s, in_width, bayes)
    return Tower(body, s.trunk_grad), width


def _mlp(s: TowerSettings, in_width: int, bayes: BayesSettings) -> tuple[nn.Module, int]:
    layers: list[nn.Module] = []
    width = in_width
    for _ in range(s.depth):
        layers += [nn.Linear(width, s.width), nn.GELU(), nn.Dropout(s.dropout)]
        width = s.width
    return nn.Sequential(*layers), width


class SkipMlp(nn.Module):
    """Linear(x) + mlp(x): the linear path is a ridge-like reading of the inputs, the mlp adds what is not linear. The
    mlp path starts at zero, so the tower starts as the linear reading (blind audit 2026-12-22: a plain mlp tower read
    its inputs worse than a ridge)."""

    def __init__(self, mlp: nn.Sequential, in_width: int, width: int):
        super().__init__()
        self.linear, self.mlp, self.out = nn.Linear(in_width, width), mlp, nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.out(self.mlp(x))


def _skip_mlp(s: TowerSettings, in_width: int, bayes: BayesSettings) -> tuple[nn.Module, int]:
    if s.depth < 1:
        raise ValueError(f"tower kind 'skip_mlp' needs depth >= 1, got {s.depth}")
    return SkipMlp(_mlp(s, in_width, bayes)[0], in_width, s.width), s.width


def _identity(s: TowerSettings, in_width: int, bayes: BayesSettings) -> tuple[nn.Module, int]:
    return nn.Identity(), in_width


def _bayes_mlp(s: TowerSettings, in_width: int, bayes: BayesSettings) -> tuple[nn.Module, int]:
    return bayes_mlp_body(s.depth, s.width, s.dropout, in_width, bayes), (s.width if s.depth else in_width)


TOWERS.register("mlp", _mlp, version=1, doc="depth x (Linear, GELU, Dropout) of the given width")
TOWERS.register("skip_mlp", _skip_mlp, version=1, doc="Linear(x) + mlp(x), the mlp path zero at the start")
TOWERS.register("bayes_mlp", _bayes_mlp, version=1,
                doc="like mlp with every Linear a BayesLinear (the KL joins the loss through extra_loss)")
TOWERS.register("identity", _identity, version=1, doc="the inputs as they are (no parameters)")
