"""Modular model: strict settings, presets, Flow, registries."""

import json

import pytest

from nig_timenet_torch.core.registry import UnknownNameError
from nig_timenet_torch.model.modular.flow import Flow
from nig_timenet_torch.model.modular.presets import PRESETS, preset
from nig_timenet_torch.model.modular.registry import STEMS, TOWERS, TRUNKS
from nig_timenet_torch.model.modular.settings import ModularSettings


def test_unknown_keys_raise_top_level_and_dotted():
    with pytest.raises(ValueError, match="unknown key"):
        ModularSettings.from_dict({"stemm": {}})
    with pytest.raises(ValueError, match="unknown key"):
        ModularSettings.from_dict({"towers": {"mean": {"widht": 3}}})
    with pytest.raises(ValueError, match="unknown key"):
        ModularSettings().updated({"towers.mean.widht": 3})
    with pytest.raises(ValueError, match="unknown key"):
        ModularSettings().updated({"nope": 1})


def test_round_trip_and_updated():
    s = ModularSettings().updated({"towers.mean.width": 64, "towers.mean.reads": ["h", "h"],
                                   "heads.targets": ["close"]})
    assert s.towers.mean.width == 64 and s.towers.mean.reads == ("h", "h") and s.heads.targets == ("close",)
    d = json.loads(json.dumps(s.to_dict()))
    assert ModularSettings.from_dict(d) == s
    assert ModularSettings().updated(towers={"uncertainty": {"width": 5}}).towers.uncertainty.width == 5


def test_defaults_route_uncertainty_and_confidence_away_from_the_trunk():
    t = ModularSettings().towers
    assert (t.mean.trunk_grad, t.classification.trunk_grad) == (1.0, 1.0)
    assert (t.uncertainty.trunk_grad, t.confidence.trunk_grad) == (0.0, 0.0)


def test_validation():
    for bad in ({"heads.targets": ("up",)}, {"heads.label_scale": "x"}, {"heads.alpha_min": 1.0},
                {"stem.input_scaler": "standard"}, {"towers.mean.reads": ()}, {"stem.d_model": 0}):
        with pytest.raises((ValueError, UnknownNameError)):
            ModularSettings().updated(bad)


def test_presets_compose_and_unknown_raises():
    assert preset("small") == ModularSettings()
    s = preset("tiny", "coupled", "gru")
    assert s.stem.d_model == 8 and s.trunk.kind == "gru" and s.towers.uncertainty.trunk_grad == 1.0
    assert preset("gru", base=preset("tiny")).stem.d_model == 8
    with pytest.raises(KeyError, match="unknown preset"):
        preset("nope")
    assert set(PRESETS) == {"small", "coupled", "gru", "difficulty", "tiny", "bayes_last", "bayes_tower",
                           "moe2", "moe4", "relative", "market",
                           "moe4_dense", "fixed3", "comp2", "comp2_nobal", "comp2_abs", "comp4", "comp4_nobal",
                           "branched", "tail4", "wta4", "wtan4", "direct", "causal_last", "xs_center",
                           "close_trunk"}


def test_flow_errors_name_the_stage_and_list_names():
    import torch
    f = Flow()
    f.put("x", torch.zeros(1))
    with pytest.raises(KeyError, match=r"stage 'towers.mean' reads 'h'.*\['x'\]"):
        f.get("h", "towers.mean")
    with pytest.raises(KeyError, match="already written"):
        f.put("x", torch.zeros(1))
    assert f.names() == ["x"] and "x" in f and len(f) == 1


def test_registries_hold_the_components_and_reject_unknown_names():
    assert {"patch_linear", "linear"} <= set(STEMS) and {"transformer", "gru", "mlp"} <= set(TRUNKS)
    assert {"mlp", "identity"} <= set(TOWERS)
    with pytest.raises(UnknownNameError, match="patch_linear"):
        STEMS.get("patch_lienar")
