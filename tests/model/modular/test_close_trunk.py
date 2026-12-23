"""towers.trunk_targets / preset close_trunk (owner 2026-12-20): the trunk learns from the close towers only; high and
low keep their towers, heads and outputs but send no gradient into the stem or the trunk."""

import pytest
import torch

from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.presets import preset
from nig_timenet_torch.model.modular.settings import TowersSettings
from tests.model.modular.helpers import TARGETS, fitted, grads_of


def _loss(model, x, target):
    out = model(x)
    spec = head_spec("nig_regression", target)
    cls = head_spec("binary_classification", target)
    return out[spec.output_keys["mu"]].sum() + out[cls.output_keys["logits"]].sum()


def test_preset_values():
    s = preset("close_trunk")
    assert s.trunk.n_layers == 4 and s.trunk.causal is False
    assert s.towers.split == "per_target" and s.towers.trunk_targets == ("close",)
    assert preset("small").towers.trunk_targets is None and preset("small").trunk.n_layers == 2


def test_only_the_close_towers_reach_the_trunk():
    model, x, _ = fitted("tiny", "close_trunk")
    rows = {r["stage"]: r for r in model.describe()}
    for t in TARGETS:
        for g in ("mean", "classification"):
            assert rows[f"towers.{g}.{t}"]["trunk_grad"] == (1.0 if t == "close" else 0.0)
    for t in ("high", "low"):
        g = grads_of(model, _loss(model, x, t), {"stem", "trunk"})
        assert all(float(v.abs().sum()) == 0.0 for v in g.values())          # nothing reaches stem / trunk
        own = grads_of(model, _loss(model, x, t), {"towers"})
        assert any(float(v.abs().sum()) > 0.0 for v in own.values())          # but their own towers learn
    g = grads_of(model, _loss(model, x, "close"), {"stem", "trunk"})
    assert any(float(v.abs().sum()) > 0.0 for v in g.values())


def test_outputs_are_the_same_keys_as_before():
    torch.manual_seed(0)
    a = build_modular(16, 18, preset=("tiny",))
    b = build_modular(16, 18, preset=("tiny", "close_trunk"))
    assert a.heads.output_names() == b.heads.output_names() and len(b.heads.output_names()) == 24


def test_refused_settings():
    with pytest.raises(ValueError, match="per_target"):
        TowersSettings(trunk_targets=("close",))
    with pytest.raises(ValueError, match="subset"):
        TowersSettings(split="per_target", trunk_targets=("open",))
    with pytest.raises(ValueError, match="heads.targets"):
        preset("small").updated({"heads.targets": ("high", "low"), "towers.split": "per_target",
                                 "towers.trunk_targets": ("close",)})
