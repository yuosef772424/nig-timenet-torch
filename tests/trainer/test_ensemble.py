"""trainer.ensemble (owner 2026-12-11, vmap on the TPU): K members trained in lockstep equal K solo ``Trainer.fit``
runs on the same batch order (no dropout), branched (per-branch clip) and plain (global clip, the model's
regularisation), with EMA and an lr schedule; a stacked checkpoint resumes, stacked or solo.
Tolerances: with SGD the two agree to float noise (1e-8 measured); Adam divides by sqrt(v), which amplifies that noise
in coordinates whose gradient is near zero (3e-5 measured over 9 steps), so the AdamW runs get a looser bound and the
stacked AdamW step itself is checked exactly on given gradients."""

import copy

import pytest
import torch

from nig_timenet_torch.core.seeds import seed_everything
from nig_timenet_torch.trainer.ensemble import Member, fit_stacked
from nig_timenet_torch.trainer.schedules import LrSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from tests.trainer.fixture_setup import build_model, trainer_config

from .helpers import identity_for
from .test_branched import BRANCHED, ToyBranched, _cfg, _data

FS = FitSettings(epochs=3, batch_size=32, seed=0, grad_clip_norm=0.5, ema_decay=0.9,
                 lr=LrSettings(lr_initial=1e-2, lr_min=1e-3, kind="cosine", total_epochs=3))
#: optimizer -> (weight atol, history rel)
TOL = {"sgd": (1e-6, 1e-5), "adamw": (2e-4, 1e-3)}
OPTS = {"sgd": lambda ps: torch.optim.SGD(ps, lr=1e-2, momentum=0.9, weight_decay=0.05),
        "adamw": lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.05)}
_opt = OPTS["adamw"]


def _toy(seed: int, opt=_opt) -> Trainer:
    seed_everything(seed)
    return Trainer(ToyBranched(), _cfg(BRANCHED), optimizer=opt)


def _plain(seed: int, opt=_opt) -> Trainer:
    seed_everything(seed)
    cfg = copy.deepcopy(trainer_config())
    cfg["loss"]["use_uncertainty_weighting"] = False      # Kendall is refused by the stacked fit
    return Trainer(build_model(16, 18), cfg, optimizer=opt)


def _plain_data(n: int, seed: int):
    from tests.trainer.fixture_setup import load_fixture
    x, y = load_fixture(n + 48)
    return (x[:n], {k: v[:n] for k, v in y.items()}), (x[n:], {k: v[n:] for k, v in y.items()})


def _close(a: Trainer, b: Trainer, atol: float = TOL["adamw"][0]) -> None:
    sa, sb = a.model.state_dict(), b.model.state_dict()
    for k in sa:
        assert torch.allclose(sa[k], sb[k], atol=atol), (k, (sa[k] - sb[k]).abs().max())


def _rows_close(ha: list[dict], hb: list[dict], rel: float) -> None:
    assert len(ha) == len(hb)
    for ra, rb in zip(ha, hb, strict=True):
        assert ra.keys() == rb.keys()
        for k in ra:
            assert ra[k] == pytest.approx(rb[k], rel=rel, abs=rel / 10), k


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("kind", ["branched", "plain"])
def test_stacked_members_equal_solo_runs_on_the_same_order(tmp_path, kind, opt):
    atol, rel = TOL[opt]
    make = lambda s: (_toy if kind == "branched" else _plain)(s, OPTS[opt])  # noqa: E731
    if kind == "branched":
        (x, y), (xv, yv) = _data(96), _data(32, seed=1)
    else:
        (x, y), (xv, yv) = _plain_data(96, 0)
    seeds = (0, 1, 2)
    solo = [make(s) for s in seeds]
    stacked = [make(s) for s in seeds]
    for s, t in zip(seeds, solo, strict=True):
        t.fit(x, y, xv, yv, FS, run_dir=tmp_path / f"solo{s}", identity=identity_for(FS))
    members = [Member(t, FS, tmp_path / f"st{s}", identity_for(FS)) for s, t in zip(seeds, stacked, strict=True)]
    results = fit_stacked(members, x, y, xv, yv)
    for a, b in zip(solo, stacked, strict=True):
        _close(a, b, atol)
    solo_hist = [torch.load(tmp_path / f"solo{s}" / "checkpoint.pt", weights_only=False)["history"] for s in seeds]
    for r, h in zip(results, solo_hist, strict=True):
        _rows_close(r.history, h, rel)


def test_one_stacked_adamw_step_equals_each_members_own_step():
    from nig_timenet_torch.trainer.ensemble import _Stack

    def set_grads(t, g):
        for n, p in t.model.named_parameters():
            p.grad = g[n].clone()

    stacked, solo = [_toy(s) for s in (0, 1, 2)], [_toy(s) for s in (0, 1, 2)]
    names = [n for n, _ in solo[0].model.named_parameters()]
    torch.manual_seed(5)
    g1, g2 = ([{n: torch.randn_like(p) for n, p in t.model.named_parameters()} for t in solo] for _ in range(2))
    for t, r, g in zip(stacked, solo, g1, strict=True):   # one solo step each first: the members carry state
        for tr in (t, r):
            set_grads(tr, g)
            tr.optimizer.step()
            tr.optimizer.zero_grad(set_to_none=True)
    for r, g in zip(solo, g2, strict=True):
        set_grads(r, g)
        r.optimizer.step()
    st = _Stack([Member(t, FS) for t in stacked], stacked[0].model, names, [names])
    st.step({n: torch.stack([g[n] for g in g2]) for n in names})
    st.unstack()
    for t, r in zip(stacked, solo, strict=True):
        _close(t, r, atol=1e-7)
        ps, pr = dict(t.model.named_parameters()), dict(r.model.named_parameters())
        for n in names:
            a_, b_ = t.optimizer.state[ps[n]], r.optimizer.state[pr[n]]
            assert torch.equal(a_["step"], b_["step"])
            assert torch.allclose(a_["exp_avg_sq"], b_["exp_avg_sq"], rtol=1e-6, atol=1e-12)


def test_a_stacked_checkpoint_resumes_stacked_and_solo(tmp_path):
    (x, y), (xv, yv) = _data(96), _data(32, seed=1)
    one = FitSettings(**{**FS.__dict__, "epochs": 1})
    straight = [_toy(s) for s in (0, 1)]
    fit_stacked([Member(t, FS, tmp_path / f"a{i}", identity_for(FS)) for i, t in enumerate(straight)], x, y, xv, yv)
    cut = [_toy(s) for s in (0, 1)]
    fit_stacked([Member(t, one, tmp_path / f"b{i}", identity_for(one)) for i, t in enumerate(cut)], x, y, xv, yv)
    again = [_toy(s) for s in (0, 1)]       # a fresh process: the checkpoint is all it has
    fit_stacked([Member(again[0], FS, tmp_path / "b0", identity_for(FS))], x, y, xv, yv)   # stacked resume (K=1)
    _close(straight[0], again[0])
    again[1].fit(x, y, xv, yv, FS, run_dir=tmp_path / "b1", identity=identity_for(FS))     # solo resume
    _close(straight[1], again[1])


def test_switches_it_does_not_reproduce_are_refused():
    t = _toy(0)
    with pytest.raises(ValueError, match="share every FitSettings field"):
        fit_stacked([Member(t, FS), Member(_toy(1), FitSettings(**{**FS.__dict__, "batch_size": 16}))], *_data(),
                    *_data(32, seed=1))
    cfg = copy.deepcopy(trainer_config())
    seed_everything(0)
    kendall = Trainer(build_model(16, 18), cfg, optimizer=_opt)
    if kendall.uncertainty_layer is not None:
        with pytest.raises(ValueError, match="Kendall"):
            fit_stacked([Member(kendall, FS)], None, None, None, None)


@pytest.mark.parametrize("kw", [{}, {"is_causal": True}, {"gqa": True}, {"mask": True}])
def test_math_attention_equals_the_fused_one(kw):
    from nig_timenet_torch.trainer.ensemble import math_sdpa
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 4, 5, 8, generator=g) for _ in range(3))
    args = {"is_causal": kw.get("is_causal", False)}
    if kw.get("gqa"):
        k, v, args["enable_gqa"] = k[:, :2], v[:, :2], True
    if kw.get("mask"):
        m = torch.rand(5, 5, generator=g) > 0.3
        m[:, 0] = True
        args["attn_mask"] = m
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, **args)
    assert torch.allclose(math_sdpa(q, k, v, **args), ref, atol=1e-6)
