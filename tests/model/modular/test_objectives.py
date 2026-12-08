"""Trunk objective `difficulty` (owner O-9): train-fitted ridge, head, loss, wiring, a known answer (E5)."""

import math

import numpy as np
import pytest
import torch

from nig_timenet_torch.core.schema import LAST_COLUMNS, TARGET_COLUMNS, reg_label_key
from nig_timenet_torch.data_io.synthetic import oracle_keys
from nig_timenet_torch.data_io.synthetic_regime import RegimeSyntheticSettings, build_regime_synthetic
from nig_timenet_torch.model.heads import AUX_TASK_TYPES, head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.objectives import RidgeBaseline
from nig_timenet_torch.model.scalers import InputScaler, fit_scalers
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.trainer.tasks import difficulty_task_loss, with_defaults
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow.settings import RunSettings, TrainSettings
from tests.model.modular.helpers import F, T, data, fitted

SPEC = head_spec("difficulty", "close")
CLOSE = reg_label_key("close")


def test_kind_none_is_the_model_of_today():
    torch.manual_seed(0)
    plain = build_modular(T, F, preset="tiny")
    torch.manual_seed(0)
    none = build_modular(T, F, preset=("tiny",), overrides={"trunk_objective.kind": "none"})
    assert none.trunk_objective is None and none.aux_kinds == {} and none.aux_options == {}
    assert list(plain.state_dict()) == list(none.state_dict())
    x, y = data()
    fit_scalers(plain, x, y)
    fit_scalers(none, x, y)
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), none.state_dict().values(), strict=True))
    plain.eval(), none.eval()
    out_a, out_b = plain(x), none(x)
    assert list(out_a) == list(out_b) and all(torch.equal(out_a[k], out_b[k]) for k in out_a)


def test_difficulty_adds_only_its_own_parameters_and_outputs():
    torch.manual_seed(0)
    plain = build_modular(T, F, preset="tiny")
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny", "difficulty"))
    extra = set(model.state_dict()) - set(plain.state_dict())
    assert extra and all(k.startswith("trunk_objective.") for k in extra)
    assert all(torch.equal(plain.state_dict()[k].nan_to_num(-1.0), v.nan_to_num(-1.0))   # unfitted buffers are NaN
               for k, v in model.state_dict().items() if k not in extra)
    assert model.aux_kinds == {"close": ["difficulty"]} and model.aux_options == {"difficulty": {"eps": 1e-4}}


def test_the_ridge_is_fitted_on_the_rows_passed_and_a_planted_linear_label_is_recovered():
    x, _ = data(n=256)
    w = torch.randn(T * F, generator=torch.Generator().manual_seed(1)) * 0.01
    scaler = InputScaler(F)
    scaler.fit(x)
    flat = scaler(x).reshape(len(x), -1)
    y = flat @ w + 0.5
    ridge = RidgeBaseline(T, F, 1e-6, scaler)
    with pytest.raises(RuntimeError, match="not fitted"):
        ridge(x)
    ridge.fit(x, y)
    assert torch.allclose(ridge(x), y, atol=1e-4) and float(ridge.intercept) == pytest.approx(0.5, abs=3e-3)
    # rows that were not passed do not change it: refit on the same rows with other rows around gives the same buffers
    before = ridge.coef.clone()
    x_other, _ = data(n=64, seed=9)
    ridge.fit(x, y)
    _ = ridge(x_other)
    assert torch.equal(ridge.coef, before)


def test_fit_scalers_calls_fit_from_rows_on_the_train_rows_only_and_leaves_other_models_alone():
    model, x, y = fitted("tiny", "difficulty")
    ridge = model.trunk_objective.ridge
    assert torch.isfinite(ridge.coef).all()
    n = 20
    state = fit_scalers(model, x[:n], {k: v[:n] for k, v in y.items()})
    assert state["trunk_objective"]["rows"] == n
    plain = build_modular(T, F, preset="tiny")
    assert not any(hasattr(m, "fit_from_rows") for m in plain.modules())
    assert not any(k.startswith("trunk_objective") for k in fit_scalers(plain, x, y))


def test_the_objective_loss_reaches_stem_and_trunk_but_the_ridge_buffers_get_no_gradient():
    model, x, y = fitted("tiny", "difficulty")
    tr = flat_run._trainer(RunSettings(run_dir="unused"), model, tuple(TARGET_COLUMNS))
    assert SPEC.name in tr.targets_cfg and SPEC.name not in tr.kendall_task_names
    model.zero_grad()
    _, _, per_target, _ = tr.compute_losses(x, y, training=True)
    per_target[SPEC.name].backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    for part in ("stem.", "trunk.", "trunk_objective.head."):
        assert any(g is not None and float(g.abs().sum()) > 0 for n, g in grads.items() if n.startswith(part)), part
    assert all(g is None or float(g.abs().sum()) == 0 for n, g in grads.items()
               if n.startswith(("towers.", "heads.")))
    assert not any(n.startswith("trunk_objective.ridge") for n in grads)            # buffers, not parameters


def test_the_loss_is_zero_at_the_target_weights_rows_and_the_stat_is_mae():
    y = torch.randn(64, generator=torch.Generator().manual_seed(3)) * 0.02
    ridge = torch.randn(64, generator=torch.Generator().manual_seed(4)) * 0.01
    cfg = with_defaults("difficulty", {"output_keys": SPEC.output_keys})
    target = torch.log((y - ridge).abs() + cfg["eps"])
    loss, stats = difficulty_task_loss(y, {SPEC.output_keys["pred"]: target, SPEC.output_keys["ridge"]: ridge}, cfg, {})
    assert float(loss) == pytest.approx(0.0, abs=1e-7) and float(stats["mae"]) == pytest.approx(0.0, abs=1e-6)
    pred = target + 2.0
    out = {SPEC.output_keys["pred"]: pred, SPEC.output_keys["ridge"]: ridge}
    full = float(difficulty_task_loss(y, out, cfg, {})[0])
    assert full == pytest.approx(1.0 * (2.0 - 0.5), rel=1e-5)                     # Huber(2, delta 1) = 1.5
    w = torch.zeros(64)
    w[:8] = 1.0
    bad = pred.clone()
    bad[8:] = target[8:] + 50.0                                                     # rows with weight 0 are ignored
    weighted = difficulty_task_loss(y, {**out, SPEC.output_keys["pred"]: bad}, cfg, {}, sample_weight=w)
    assert float(weighted[0]) == pytest.approx(1.5, rel=1e-5)
    assert float(weighted[1]["mae"]) == pytest.approx(2.0, rel=1e-5)


def test_trainer_config_carries_the_task_and_two_epochs_train_finite():
    cfg = flat_run.trainer_config(TARGET_COLUMNS, 0.1, TrainSettings(aux_loss_weight=0.3),
                                  aux_kinds={"close": ["difficulty"]}, aux_options={"difficulty": {"eps": 1e-3}})
    assert cfg["targets"][SPEC.name]["task_type"] == "difficulty" and "difficulty" in AUX_TASK_TYPES
    assert cfg["targets"][SPEC.name]["loss_weight"] == 0.3 and cfg["targets"][SPEC.name]["eps"] == 1e-3
    assert SPEC.name not in flat_run.trainer_config(TARGET_COLUMNS, 0.1, TrainSettings())["targets"]
    model, x, y = fitted("tiny", "difficulty")
    tr = flat_run._trainer(RunSettings(run_dir="unused"), model, tuple(TARGET_COLUMNS))
    x2, y2 = data(n=32, seed=5)
    result = tr.fit(x, y, x2, y2, FitSettings(epochs=2, batch_size=16,
                                              early_stop=EarlyStopSettings(restore_best_weights=False)))
    assert result.epochs_done == 2
    assert all(math.isfinite(v) for h in result.history for k, v in h.items() if k.startswith(("train_", "val_"))
               and isinstance(v, float))
    assert any(SPEC.name in k for h in result.history for k in h)


def test_known_answer_on_e5_the_ridge_residual_ranks_the_oracle_sd():
    s = RegimeSyntheticSettings(n_coins=12, n_bars=2000, seed=2)
    ds = build_regime_synthetic(s)
    x = torch.as_tensor(np.asarray(ds[f"X_{s.base_tf}"]))
    y = torch.as_tensor(np.asarray(ds[CLOSE]))
    sd = np.asarray(ds[oracle_keys("close")[1]], np.float64)
    ts = np.asarray(ds["last_candles"])[:, LAST_COLUMNS.index("timestamp")]
    train = ts <= np.quantile(ts, 0.7)                                           # the first 70 % of TIME
    scaler = InputScaler(x.shape[-1])
    scaler.fit(x[train])
    ridge = RidgeBaseline(x.shape[1], x.shape[2], 1.0, scaler)
    ridge.fit(x[train], y[train])
    target = torch.log((y - ridge(x)).abs() + 1e-4).numpy()
    rho = metrics.spearman(target[~train], sd[~train])
    print(f"E5 difficulty target vs oracle sd (held-out 30 % of time): Spearman {rho:.3f}")
    assert rho > 0.2
