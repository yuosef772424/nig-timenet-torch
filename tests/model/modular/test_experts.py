"""Modular model MX6: regime, routers (softmax_topk, fixed_regime) and routed experts."""

import math

import pytest
import torch

from nig_timenet_torch.core.seeds import seed_everything
from nig_timenet_torch.model.architectures import ModelSettings, build_model
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.experts import SoftmaxTopK
from nig_timenet_torch.model.modular.registry import ROUTERS
from nig_timenet_torch.model.modular.settings import RouterSettings
from nig_timenet_torch.model.scalers import fit_scalers
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from tests.model.modular.helpers import F, T, data, fitted, grads_of, loss_of
from tests.trainer.fixture_setup import load_fixture, trainer_config


def test_no_routed_experts_is_exactly_the_plain_model():
    x, y = data()
    torch.manual_seed(0)
    a = build_modular(T, F, preset=("tiny",))
    torch.manual_seed(0)
    b = build_modular(T, F, preset=("tiny",), overrides={"experts.n_shared": 3, "router.top_k": 2})
    assert [s["stage"] for s in b.describe()] == [s["stage"] for s in a.describe()] and b.router is None
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v.nan_to_num(-1.0), b.state_dict()[k].nan_to_num(-1.0)) for k, v in a.state_dict().items())
    for m in (a, b):
        fit_scalers(m, x, y)
    assert b.router_stats() == {}
    out_a, out_b = a.eval()(x), b.eval()(x)
    assert all(torch.equal(out_a[k], out_b[k]) for k in out_a)


def test_one_routed_expert_is_one_mlp_plus_the_residual():
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny", "moe2"),
                          overrides={"experts.n_shared": 0, "experts.n_routed": 1, "experts.dropout": 0.0})
    x, y = data()
    fit_scalers(model, x, y)
    model.eval()
    h = torch.randn(5, model.settings.stem.d_model)
    gates = model.router(model.regime(x[:5]))["gates"]
    assert torch.equal(gates, torch.ones(5, 1))
    block = model.experts
    mlp = torch.nn.Sequential(torch.nn.Linear(h.shape[1], 32), torch.nn.GELU())
    with torch.no_grad():
        mlp[0].weight.copy_(block.routed.w[0][0].T)
        mlp[0].bias.copy_(block.routed.b[0][0])
        expected = h + block.proj(mlp(h))
    assert torch.allclose(block(h, gates), expected, atol=1e-6)


@pytest.mark.parametrize("preset, k", [("moe2", 1), ("moe4", 2), ("moe4_dense", 4)])
def test_gates(preset, k):
    model, x, _ = fitted("tiny", preset)
    flow = model.eval().forward_flow(x)
    g = flow.get("gates", "test")
    assert g.shape == (32, model.settings.experts.n_routed) and flow.get("router_logits", "test").shape == g.shape
    assert (torch.allclose(g.sum(-1), torch.ones(32), atol=1e-6) if k > 1
            else bool(((g > 0) & (g <= 1)).sum(-1).eq(1).all()))
    assert bool(((g > 0).sum(-1) == k).all())
    assert flow.get("regime", "test").shape == (32, 3 * F) and not flow.get("regime", "test").requires_grad


def test_bias_balancing_moves_in_training_only():
    router = SoftmaxTopK(RouterSettings(top_k=1, bias_rate=0.1), 3, 4)
    with torch.no_grad():
        router.fc.weight.zero_()
        router.fc.bias.copy_(torch.tensor([5.0, 0.0, 0.0]))     # expert 0 gets every row
    regime = torch.randn(16, 4)
    router.eval()
    router(regime)
    assert torch.equal(router.bias, torch.zeros(3)) and router.stats()["load"] == [1.0, 0.0, 0.0]
    router.train()
    router(regime)
    b = router.bias
    assert torch.allclose(b, torch.tensor([-0.1, 0.1, 0.1]))
    st = router.stats()
    assert set(st) == {"load", "gate_entropy", "row_share", "bias"} and st["row_share"] == [1.0, 0.0, 0.0]
    assert st["bias"] == [float(v) for v in b]
    before = b.clone()
    router.eval()
    router(regime)
    assert torch.equal(router.bias, before)


def test_accumulated_stats_cover_every_eval_batch_not_the_last_one():
    router = SoftmaxTopK(RouterSettings(top_k=1, bias_rate=0.1), 3, 4)
    with torch.no_grad():
        router.fc.weight.zero_()
        router.fc.weight[1, 0] = 10.0
        router.fc.bias.copy_(torch.tensor([0.5, 0.0, 0.0]))
    a, b = torch.randn(24, 4), torch.randn(8, 4)
    a[:, 0], b[:, 0] = -1.0, 1.0                              # a routes to expert 0, b to expert 1
    router.eval()
    router.reset_stats()
    router(a)
    router(b)
    last, union = router.stats(), router.stats(accumulated=True)
    assert last["load"] == [0.0, 1.0, 0.0] and union["load"] == pytest.approx([0.75, 0.25, 0.0]) and union["rows"] == 32
    router.reset_stats()
    router(torch.cat([a, b]))
    once = router.stats(accumulated=True)
    assert once["load"] == pytest.approx(union["load"]) and once["gate_entropy"] == pytest.approx(union["gate_entropy"])
    assert once["row_share"] == pytest.approx(union["row_share"])
    router.reset_stats()
    router.train()                                             # training forwards (the bias moves) are not accumulated
    router(a)
    assert router.stats(accumulated=True) == {}
    model, x, _ = fitted("tiny", "moe4")
    model.eval()
    model.reset_router_stats()
    model(x[:16])
    model(x[16:])
    assert model.router_stats(accumulated=True)["rows"] == len(x)


def test_z_loss_only_when_asked_and_training():
    for z, training, nonzero in ((0.0, True, False), (0.5, True, True), (0.5, False, False)):
        model, x, _ = fitted("tiny", "moe4", overrides={"router.z_loss": z})
        model.train(training)
        model(x)
        assert (float(model.regularization_loss().detach()) > 0) is nonzero, (z, training)


@pytest.mark.parametrize("preset", ["moe2", "moe4", "moe4_dense"])
def test_gradients_routing_with_experts(preset):
    model, x, _ = fitted("tiny", preset)
    trunk_side = {"stem", "trunk", "experts", "router"}
    for keys in (("nu", "alpha", "beta"), ("confidence",)):
        g = grads_of(model, loss_of(model, x, keys), trunk_side)
        assert g and all(bool((v == 0).all()) for v in g.values()), (preset, keys)
    g = grads_of(model, loss_of(model, x, ("mu",)), trunk_side)
    assert any(bool((v != 0).any()) for n, v in g.items() if n.startswith("experts"))


@pytest.mark.parametrize("preset", ["moe2", "moe4"])
def test_gradients_reach_router_and_selected_experts(preset):
    model, x, _ = fitted("tiny", preset)
    out = model(x)
    loss = sum(out[k].sum() for k in ("y_high", "y_close", "y_low"))
    params = dict(model.named_parameters())
    names = [n for n in params if n.startswith(("router", "experts.routed"))]
    grads = dict(zip(names, torch.autograd.grad(loss, [params[n] for n in names], allow_unused=True), strict=True))
    assert any(g is not None and bool((g != 0).any()) for n, g in grads.items() if n.startswith("router"))
    gates = model.forward_flow(x).get("gates", "test")
    for e in range(model.settings.experts.n_routed):
        gw = grads["experts.routed.w.0"][e]
        assert bool((gw != 0).any()) == bool((gates[:, e] > 0).any()), e


def test_fixed_regime_terciles():
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny", "fixed3"), overrides={"regime.channels": [2, 5]})
    x, y = data(300)
    x = x * torch.linspace(0.2, 3.0, 300)[:, None, None]       # a spread of window stds
    with pytest.raises(RuntimeError, match="not fitted"):
        model.router(model.regime.__call__(x[:2]))
    info = fit_scalers(model, x, y)
    edges = model.router.edges
    assert edges[0] < edges[1] and "router" in info
    stat = model.regime(x)[:, 0]
    gates = model.eval().forward_flow(x).get("gates", "test")
    assert torch.equal(gates.argmax(-1), (stat[:, None] > edges).sum(-1))
    assert bool((gates.sum(-1) == 1).all()) and set(gates.sum(0).long().tolist()) <= set(range(70, 140))
    with pytest.raises(ValueError, match="must be 3"):
        build_modular(T, F, preset=("tiny", "fixed3"), overrides={"experts.n_routed": 4})


def test_router_reads_guard():
    ROUTERS.register("zz_bad", lambda s, n, w, r: SoftmaxTopK(s, n, w), version=1, reads=("x",), doc="test")
    try:
        with pytest.raises(ValueError, match=r"may read only \('regime', 'h'\)"):
            build_modular(T, F, preset=("tiny", "moe2"), overrides={"router.kind": "zz_bad"})
    finally:
        ROUTERS.unregister("zz_bad")


def test_expert_tower_guard():
    with pytest.raises(ValueError, match="no tower reads 'h.moe'"):
        build_modular(T, F, preset=("tiny",), overrides={"experts.n_routed": 2})
    with pytest.raises(KeyError, match=r"stage 'towers.mean' reads \['h.moe'\]"):
        build_modular(T, F, preset=("tiny",), overrides={"towers.mean.reads": ["h.moe"]})


def test_describe_lists_the_new_stages():
    model, _, _ = fitted("tiny", "moe4")
    rows = model.describe()
    assert [r["stage"] for r in rows][:5] == ["stem", "trunk", "regime", "router", "experts"]
    assert sum(r["n_params"] for r in rows) == sum(p.numel() for p in model.parameters())


def test_trainer_fit_with_moe4():
    seed_everything(0)
    x, y = load_fixture(160)
    model = build_model(ModelSettings("modular", {"preset": ["tiny", "moe4"]}), x.shape[1], x.shape[2])
    fit_scalers(model, x[:96], {k: v[:96] for k, v in y.items()})
    trainer = Trainer(model, trainer_config(), optimizer=lambda ps: torch.optim.AdamW(ps, lr=1e-3))
    result = trainer.fit(x[:96], {k: v[:96] for k, v in y.items()}, x[96:], {k: v[96:] for k, v in y.items()},
                         FitSettings(epochs=2, batch_size=32, early_stop=EarlyStopSettings(restore_best_weights=False)))
    assert result.epochs_done == 2
    assert all(math.isfinite(v) for h in result.history for k, v in h.items()
               if k.startswith(("train_", "val_")) and isinstance(v, float))
    assert model.router_stats()["load"] and all(math.isfinite(v) for v in model.router_stats()["bias"])
