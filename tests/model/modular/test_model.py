"""Modular model: the boundary contract, gradient routing, describe(), build kwargs, components, trainer, floors."""

import math

import numpy as np
import pytest
import torch

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.core.seeds import seed_everything
from nig_timenet_torch.eval.nig_floor import nig_floors
from nig_timenet_torch.model.architectures import ARCHITECTURES, ModelSettings, architecture_contract, build_model
from nig_timenet_torch.model.contract import check_contract
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.scalers import fit_scalers
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from tests.model.modular.helpers import TARGETS, F, T, data, fitted
from tests.trainer.fixture_setup import load_fixture, trainer_config


def test_registered_and_default_unchanged():
    assert "modular" in ARCHITECTURES and ModelSettings().architecture == "nig_timenet_v2"
    assert type(build_model(ModelSettings("modular"), T, F)).__name__ == "ModularModel"


def test_matches_the_tiny_mlp_contract():
    model, x, _ = fitted("tiny")
    check_contract(model, architecture_contract(ModelSettings("tiny_mlp"), T, F), x[:4])


def _grads(model, loss, prefixes):
    params = {n: p for n, p in model.named_parameters() if n.split(".")[0] in prefixes}
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    return {n: (torch.zeros_like(params[n]) if g is None else g) for n, g in zip(params, grads, strict=True)}


def _loss(model, x, suffixes):
    out = model(x)
    return sum(out[head_spec("nig_regression", t).output_keys[k]].sum() for t in TARGETS for k in suffixes)


@pytest.mark.parametrize("keys, own", [(("nu", "alpha", "beta"), "towers.uncertainty"),
                                       (("confidence",), "towers.confidence")])
def test_gradient_routing_table(keys, own):
    model, x, _ = fitted("tiny")
    trunk_side = {"stem", "trunk"}
    g = _grads(model, _loss(model, x, keys), trunk_side)
    assert g and all(bool((v == 0).all()) for v in g.values()), "trunk_grad 0 must give EXACTLY zero"
    mine = _grads(model, _loss(model, x, keys), {"towers"})
    assert any(bool((v != 0).any()) for n, v in mine.items() if n.startswith(own))
    coupled, x2, _ = fitted("tiny", "coupled")
    g2 = _grads(coupled, _loss(coupled, x2, keys), trunk_side)
    assert any(bool((v != 0).any()) for v in g2.values()), "coupled: the loss reaches the trunk"


def test_confidence_loss_does_not_reach_the_uncertainty_tower():
    model, x, _ = fitted("tiny")
    g = _grads(model, _loss(model, x, ("confidence",)), {"towers"})
    assert all(bool((v == 0).all()) for n, v in g.items() if n.startswith("towers.uncertainty"))


def test_describe_rows_sum_to_the_parameter_count():
    model, _, _ = fitted("tiny")
    rows = model.describe()
    assert [r["stage"] for r in rows] == ["stem", "trunk", "towers.mean", "towers.uncertainty", "towers.confidence",
                                          "towers.classification", "heads"]
    assert sum(r["n_params"] for r in rows) == sum(p.numel() for p in model.parameters())
    assert {r["stage"]: r["trunk_grad"] for r in rows if r["stage"].startswith("towers")}["towers.confidence"] == 0.0


def test_boundary_members():
    model = build_modular(T, F, preset=("tiny",))
    modules = dict(model.named_modules())
    assert model.nig_targets == list(TARGET_COLUMNS)
    assert all(p in modules for p in model.default_probe_points + model.activation_points)
    assert set(model.head_modules()) == set(TARGET_COLUMNS) and float(model.regularization_loss()) == 0.0


def test_ordered_means_and_label_scale():
    model, x, _ = fitted("tiny")
    model.eval()
    out = model(x)
    assert bool((out["y_high"] >= out["y_close"]).all() and (out["y_close"] >= out["y_low"]).all())
    s = float(model.heads.mean.fitted_scale())
    assert s > 0 and bool((out["y_high_beta"] >= model.heads.evidence["high"].beta_min * s * s - 1e-9).all())
    off = build_modular(T, F, preset=("tiny",), overrides={"heads.ordered_means": False, "heads.label_scale": None})
    fit_scalers(off, *data())
    out = off.eval()(data()[0])
    assert off.heads.mean.fitted_scale is None
    assert out["y_close"].shape == (32, 1)


def test_other_trunks_and_stems():
    for over in ({"trunk.kind": "mlp"}, {"stem.kind": "linear"}, {"stem.patch_len": 5, "stem.patch_stride": 3},
                 {"towers.classification.kind": "identity"}, {"stem.input_scaler": "none"}):
        model = build_modular(T, F, preset=("tiny", "gru"), overrides={**over, "heads.label_scale": None})
        if over.get("stem.input_scaler") != "none":
            model.stem.input_scaler.fit(data()[0])
        assert model.eval()(data()[0])["y_high"].shape == (32, 1), over


def test_build_kwargs():
    only = build_modular(T, F, preset="tiny", price_targets=["close"], head_types={"close": ["nig_regression"]})
    assert only.nig_targets == ["close"] and not only.settings.heads.classification
    both = ["nig_regression", "binary_classification"]
    assert build_modular(T, F, head_types={t: both for t in TARGETS}).settings.heads.classification
    with pytest.raises(NotImplementedError, match="multiclass_classification"):
        build_modular(T, F, head_types={t: ["nig_regression", "multiclass_classification"] for t in TARGETS})
    with pytest.raises(TypeError):
        build_modular(T, F, hidden=3)
    with pytest.raises(KeyError, match="no earlier stage writes"):
        build_modular(T, F, overrides={"towers.mean.reads": ["nope"]})


def test_trainer_fit_with_the_same_trainer():
    seed_everything(0)
    x, y = load_fixture(160)
    model = build_model(ModelSettings("modular", {"preset": ["tiny"]}), x.shape[1], x.shape[2])
    fit_scalers(model, x[:96], {k: v[:96] for k, v in y.items()})
    trainer = Trainer(model, trainer_config(), optimizer=lambda ps: torch.optim.AdamW(ps, lr=1e-3))
    result = trainer.fit(x[:96], {k: v[:96] for k, v in y.items()}, x[96:], {k: v[96:] for k, v in y.items()},
                         FitSettings(epochs=2, batch_size=32, early_stop=EarlyStopSettings(restore_best_weights=False)))
    assert result.epochs_done == 2
    assert all(math.isfinite(v) for h in result.history for k, v in h.items() if k.startswith(("train_", "val_"))
               and isinstance(v, float))


def test_nig_floor_report_on_a_fitted_model():
    model, _, _ = fitted("tiny")
    floors = nig_floors(model)
    s = float(model.heads.mean.fitted_scale())
    assert set(floors) == {"high", "close", "low"}
    assert floors["close"]["nu"] == 0.1 and floors["close"]["alpha"] == 2.0
    assert np.isclose(floors["close"]["beta"], 0.01 * s * s)
