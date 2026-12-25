"""lab/xs, Round MASTER-DEV: the options change one part and nothing else, and a planted signal is recovered.
The official module is the copy beside the frozen paper model (``XS_OFFICIAL=folder`` reads another)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

from tests.scan import ROOT

torch = pytest.importorskip("torch")
sys.path[:0] = [str(ROOT / "lab" / "xs"), str(ROOT / "lab" / "direct")]
import wide_direct as W  # noqa: E402
import xs_dev as V  # noqa: E402
import xs_loss as L  # noqa: E402


@pytest.fixture(autouse=True)
def _no_day_mse_left_behind():
    """``use_day_mse`` registers its term for the whole process, and docs/MAP.md lists the registry."""
    yield
    from nig_timenet_torch.trainer.objectives import OBJECTIVE_TERMS
    if "day_mse" in OBJECTIVE_TERMS:
        OBJECTIVE_TERMS.unregister("day_mse")


def test_day_mse_is_the_official_loss_averaged_over_the_days():
    rng = np.random.default_rng(0)
    day = torch.tensor(np.repeat([7, 3], [100, 60]))
    ret, pred = (torch.tensor(rng.normal(size=160), dtype=torch.float32) for _ in range(2))
    want = []
    for d, k in ((7, 2), (3, 1)):                                  # int(0.025 * coins) at each end
        r, p = ret[day == d], pred[day == d]
        order = r.sort().indices[k:-k]
        v = r[order]
        want.append(float(((p[order] - (v - v.mean()) / v.std()) ** 2).mean()))
    assert float(L.day_mse(pred, ret, day)) == pytest.approx(np.mean(want), rel=1e-5)
    mixed = torch.randperm(160, generator=torch.Generator().manual_seed(0))
    assert float(L.day_mse(pred[mixed], ret[mixed], day[mixed])) == pytest.approx(np.mean(want), rel=1e-5)


def _panel(strength: float) -> tuple:
    """900 days x 40 coins x 6 inputs; the 5-day move holds ``strength`` sd of the third input two days back."""
    rng, pan = np.random.default_rng(1), object.__new__(W.Panel)
    x = rng.normal(size=(900, 40, 6)).astype(np.float32)
    signal = np.roll(x[..., 2], 2, axis=0)
    pan.u, pan.vol, pan.dev, pan.x = np.ones((900, 40), bool), np.full((900, 40), 0.05), "cpu", torch.from_numpy(x)
    noise = rng.normal(size=(900, 40, 5)).cumsum(axis=2) * 0.05
    pan.path = noise + strength * 0.05 * 5 ** 0.5 * signal[..., None] * np.arange(1, 6) / 5
    pan.high, pan.low = pan.path[..., 0] + 0.02, pan.path[..., 0] - 0.02
    days = np.arange(900)
    return pan, signal, (days < 800, (days >= 806) & (days < 840), days >= 846)


def test_abs_mse_by_hand_and_its_weights():
    rng = np.random.default_rng(1)
    day = torch.tensor(np.repeat([4, 9, 2], [50, 61, 2]))
    pred, ret = (torch.tensor(rng.normal(size=113) * s, dtype=torch.float64) for s in (1.0, 0.1))
    for kind in ("none", "real", "own"):
        want = []
        for d in (4, 9):                                           # the day of two coins is left out
            p, r = pred[day == d].numpy(), ret[day == d].numpy()
            k, order = int(0.025 * len(r)), np.argsort(r)
            p, r = p[order][k:len(r) - k], r[order][k:len(r) - k] * 10
            u = (np.argsort(np.argsort(p if kind == "own" else r)) + 0.5) / len(r)
            w = np.ones(len(r)) if kind == "none" else 0.25 + 1.5 * np.abs(2 * u - 1)
            want.append((w * (p - r) ** 2).sum() / w.sum())
        mixed = torch.randperm(113, generator=torch.Generator().manual_seed(0))
        for i in (torch.arange(113), mixed):
            assert float(L.abs_mse(pred[i], ret[i], day[i], kind)) == pytest.approx(np.mean(want), rel=1e-6)


def test_only_the_realised_rank_moves_the_best_forecast():
    """Moves with a long right tail and nothing to know about them: the honest answer is their mean."""
    rng = np.random.default_rng(0)
    day = torch.tensor(np.repeat(np.arange(400), 100))
    ret = torch.tensor(rng.exponential(0.1, 40000) - 0.1)
    know = torch.tensor(rng.normal(size=40000)) * 1e-6             # a forecast that is flat but has an order
    best = {}
    for kind in ("none", "real", "own"):
        c = torch.zeros((), dtype=torch.float64, requires_grad=True)
        L.abs_mse(c + know, ret, day, kind, drop=0.0).backward()
        best[kind] = -float(c.grad) / 2                            # a parabola of curvature 2: one step is the minimum
    assert abs(best["none"]) < 0.02 and abs(best["own"]) < 0.02 and best["real"] > 0.10


@pytest.mark.slow
@pytest.mark.parametrize("change", [None, L.use_day_mse, L.USE["abs_none"], L.USE["abs_real"], L.USE["abs_own"]])
def test_our_model_recovers_a_planted_signal_with_either_loss(change, monkeypatch):
    monkeypatch.setattr(W, "BARS", 8)
    pan, signal, parts = _panel(0.5)
    s, _ = W.fit_net(pan, None, *parts, 2, 0, 6, None, change)
    k = np.isfinite(s)
    assert W.day_ic(s[k], signal[k], np.nonzero(k)[0]) > 0.6


@pytest.mark.slow
def test_last_trains_every_epoch_and_keeps_the_last_weights(monkeypatch):
    monkeypatch.setattr(W, "BARS", 8)
    pan, _, parts = _panel(0.0)                                    # nothing to learn: a choice would stop early
    s, info = W.fit_net(pan, None, *parts, 2, 0, 5, None, L.use_day_mse, last=True)
    best, short = W.fit_net(pan, None, *parts, 2, 0, 5, None, L.use_day_mse)
    assert info["epochs"] == len(info["val_by_epoch"]) == 5 and "val_by_epoch" not in short
    assert short["best_epoch"] == 5 or not np.array_equal(s, best, equal_nan=True)


def test_only_the_close_mean_gets_the_new_loss(monkeypatch):
    from nig_timenet_torch.model.architectures import ModelSettings
    from nig_timenet_torch.model.scalers import FittedScale
    from nig_timenet_torch.workflow import flat_run
    monkeypatch.setattr(W, "BARS", 8)
    rs = W.settings(2, 0, "cpu", 1)
    t = flat_run.make_trainer(rs, ModelSettings("modular", rs.model.overrides), W.TARGETS, 8, 7, torch.device("cpu"))
    before = {o.name: o for o in t.objectives}
    assert [v.kind for v in before["mean.close"].terms] == ["nig_mean", "rank_ic"]
    assert "decision" not in before                                # the settings name a payoff loss: no head has it
    with pytest.raises(ValueError, match="scale"):                 # the head's label scale is not fitted yet
        L.use_day_mse(t)
    for part in t.model.modules():
        if isinstance(part, FittedScale):
            part.set(4.0)
    L.use_day_mse(t)
    after = {o.name: o for o in t.objectives}
    assert [v.kind for v in after["mean.close"].terms] == ["day_mse"]
    assert after["mean.close"].branch == before["mean.close"].branch
    assert all(after[k] == before[k] for k in before if k != "mean.close")


@pytest.fixture
def official():
    folder = os.environ.get("XS_OFFICIAL", str(ROOT / "lab/xs/frozen_masterens"))
    if not os.path.exists(os.path.join(folder, "master.py")):
        pytest.skip("XS_OFFICIAL does not hold the official MASTER files")
    sys.path.insert(0, folder)
    from master import MASTER
    return lambda seed=0: (torch.manual_seed(seed), MASTER(158, 32, 4, 2, 0.5, 0.5, 158, 221, 5))[1]


def test_the_variants_take_out_one_part_and_keep_the_rest(official):
    x = torch.randn(30, 8, 221)
    x[:, :, 158:] = x[:1, :, 158:]                                 # the market columns are the same for every coin
    other, moved = x.clone(), x.clone()
    other[1:, :, :158] = torch.randn(29, 8, 158)
    moved[:, :, 158:] += 1
    full, no_coins, no_gate = official().eval(), *(V.variant(official(), a).eval() for a in V.ARMS)
    assert not torch.allclose(full(x)[0], full(other)[0], atol=1e-6)
    assert torch.allclose(no_coins(x)[0], no_coins(other)[0], atol=1e-6) and not torch.allclose(no_coins(x), full(x))
    assert not torch.allclose(no_coins(x), no_coins(moved)) and torch.equal(no_gate(x), no_gate(moved))
    same = official().state_dict()
    assert all(torch.equal(v, same[k]) for n in (no_coins, no_gate) for k, v in n.state_dict().items())


@pytest.mark.parametrize("arm", V.ARMS)
def test_the_trainer_gets_the_arm_under_the_official_name(official, arm, monkeypatch):
    monkeypatch.setitem(sys.modules, "master", sys.modules["master"])   # put back afterwards
    x, want = torch.randn(9, 8, 221), V.variant(official(), arm).eval()
    V.install(arm)
    from master import MASTER  # as xs_master.main does
    torch.manual_seed(0)
    got = MASTER(d_feat=158, d_model=32, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                 gate_input_start_index=158, gate_input_end_index=221, beta=5).eval()
    assert torch.equal(got(x), want(x))


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["whole", *V.ARMS])
def test_every_arm_recovers_a_planted_signal(official, arm):
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(640, 40, 8, 221, generator=rng)
    x[..., 158:] = x[:, :1, :, 158:]                               # the market columns: the same for every coin
    signal = x[:, :, 5, 10]                                        # one feature two days back
    y = signal + torch.randn(640, 40, generator=rng)
    net = official() if arm == "whole" else V.variant(official(), arm)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for d in list(range(600)) * 3:                                 # an arm may learn more slowly, not less
        loss = ((net(x[d]) - (y[d] - y[d].mean()) / y[d].std()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        ic = [pd.Series(net(x[d]).numpy()).corr(pd.Series(signal[d].numpy()), method="spearman")
              for d in range(600, 640)]
    assert np.mean(ic) > 0.9


def test_the_jump_part_is_what_the_clip_takes_away_and_decides_as_registered():
    import xs_jump as J
    index = pd.date_range("2026-01-01", periods=2)
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [-0.5, -0.5]}, index)
    over = pd.DataFrame({"A": [0.1, 0.0], "B": [0.6, -0.3]}, index)
    assert np.allclose(J.jump_part(w, over), [-0.5 * 0.4 * 100, 0.5 * 0.1 * 100])
    assert [J.verdict(*v) for v in ((0.01, -0.02), (-0.01, -0.02), (0.01, -0.045), (0.01, -0.06))] == [
        "SUPPORTED", "UNDECIDED", "UNDECIDED", "REFUTED"]
