"""Round ARCH (lab/arch): the arms and the loss of the fast trainer agree with the parts they stand for."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

LAB = Path(__file__).parents[2] / "lab"
sys.path[:0] = [str(LAB / "arch"), str(LAB / "xs")]
import arch_nets as N  # noqa: E402
import arch_paper as Q  # noqa: E402
import arch_train as T  # noqa: E402
import xs_loss  # noqa: E402


def _rows(seed: int = 0):
    torch.manual_seed(seed)
    g = torch.repeat_interleave(torch.arange(3), torch.tensor([9, 14, 11]))
    return torch.randn(len(g), N.BACK, N.FEATS), g, torch.bincount(g).float()


def test_blocks_are_those_of_the_relative_stem():
    from nig_timenet_torch.model.cross_coin import RelativeInputs
    x, g, n = _rows()
    b = N.blocks(x, g, n)
    want = RelativeInputs()(x, g)
    assert torch.allclose(torch.cat([b[k] for k in ("own", "dev", "z", "mkt")], dim=2), want, atol=1e-5)


@pytest.mark.parametrize("arm", list(N.ARMS))
def test_every_arm_scores_a_coin_without_looking_at_the_order_of_rows(arm):
    x, g, n = _rows()
    net = N.ARMS[arm]().eval()
    with torch.no_grad():
        vol, order = torch.rand(len(g)), torch.randperm(len(g))
        p = net(N.blocks(x, g, n) | {"vol": vol}, g, n)
        q = net(N.blocks(x[order], g[order], n) | {"vol": vol[order]}, g[order], n)
    assert p.shape[0] == len(g)
    assert torch.allclose(p[order], q, atol=1e-5)


def test_the_loss_of_members_is_the_mean_of_their_losses():
    x, g, n = _rows()
    p, y = torch.randn(len(g), 4), torch.randn(len(g))
    each = torch.stack([xs_loss.day_mse(p[:, k], y, g) for k in range(4)]).mean()
    assert torch.allclose(T.loss_of(p, y, g), each, atol=1e-6)


def test_batches_hold_whole_days_once():
    size = np.array([300, 500, 400, 700, 100])
    got = T.day_batches(np.arange(5), size, np.random.default_rng(0))
    assert sorted(sum(got, [])) == list(range(5))
    assert all(sum(size[d] for d in b) <= 1024 for b in got)


def test_many_is_each_member_on_its_own_signed_inputs():
    x, g, n = _rows()
    net, b = N.ARMS["many"]().eval(), N.blocks(x, g, n)
    flat = torch.cat([b[k][:, -1:] for k in net.use], dim=2).flatten(1)
    with torch.no_grad():
        p = net(b, g, n)
        for k in (0, 7):
            h = torch.nn.functional.gelu(net.l1(flat * net.r[k]) * net.s1[k])
            h = h + torch.nn.functional.gelu(net.l2(h) * net.s2[k])
            assert torch.allclose(p[:, k], h @ net.fc[k] + net.bias[k], atol=1e-5)


@pytest.mark.parametrize("arm", ["centre", "last_centre", "many_centre", "many_days"])
def test_a_centred_arm_has_no_level_of_the_day(arm):
    x, g, n = _rows()
    p = N.ARMS[arm]().eval()(N.blocks(x, g, n), g, n)
    assert N.day_mean(p, g, n).abs().max() < 1e-5


def test_many_vol_has_no_linear_part_in_volatility_and_keeps_the_rest():
    x, g, n = _rows()
    u, free = torch.rand(len(g)), torch.randn(len(g))
    p = N.ARMS["many_vol"]().eval()(N.blocks(x, g, n) | {"vol": u}, g, n)
    c = u - N.day_mean(u, g, n)[g]
    assert N.day_mean(p * c[:, None], g, n).abs().max() < 1e-5
    once = N.unlean(free, u, g, n)
    assert torch.allclose(N.unlean(once + 3 * u + 1, u, g, n), once, atol=1e-3)


def test_half_of_many_two_sees_the_last_day_alone():
    x, g, n = _rows()
    net, far = N.ARMS["many_two"]().eval(), x.clone()
    far[:, :-1] += torch.randn_like(far[:, :-1])
    with torch.no_grad():
        p, q = net(N.blocks(x, g, n), g, n), net(N.blocks(far, g, n), g, n)
    assert torch.allclose(p[:, :8], q[:, :8], atol=1e-5) and (p[:, 8:] - q[:, 8:]).abs().max() > 1e-3


def test_the_frozen_model_scores_a_day_as_the_trainer_does_and_sees_no_later_day():
    rng, z = np.random.default_rng(0), np.load(Q.FROZEN)
    days, coins = pd.date_range("2026-01-01", periods=90), [f"C{i}" for i in range(30)]
    m = {"c": pd.DataFrame(np.exp(rng.normal(0, 0.03, (90, 30)).cumsum(axis=0)), days, coins)}
    uni = pd.DataFrame(True, days, coins)
    uni.iloc[80, 3] = False
    x = z["med"] + z["mad"] * rng.normal(size=(90, 30, N.FEATS)).astype(np.float32)
    got = Q.signal(m, uni, x, list(z["names"]), np.array([80]))
    later, m2 = x.copy(), {"c": m["c"].copy()}
    later[81:], m2["c"].iloc[81:] = 0.0, 1.0
    for a, b in zip(got, Q.signal(m2, uni, later, list(z["names"]), np.array([80])), strict=True):
        assert a.iloc[80].notna().sum() == 29 and np.isnan(a.iloc[80, 3]) and a.iloc[80].equals(b.iloc[80])
    c = [i for i in range(30) if i != 3]
    net = N.ARMS["many_vol"]()
    net.load_state_dict({k[4:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("s20/")})
    w = torch.from_numpy(np.clip((x[73:81][:, c] - z["med"]) / z["mad"], -3, 3).astype(np.float16)).float()
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().iloc[80, c].rank(pct=True).to_numpy(np.float32)
    g, n = torch.zeros(29, dtype=torch.long), torch.tensor([29.0])
    with torch.no_grad():
        p = net.eval()(N.blocks(w.transpose(0, 1), g, n) | {"vol": torch.from_numpy(vol)}, g, n).mean(1)
    assert np.allclose(got[0].iloc[80, c], pd.Series(p.numpy()).rank(pct=True))


def test_the_paper_runner_refuses_another_first_day(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["arch_paper.py", "root", "--start", "2026-07-01"])
    with pytest.raises(SystemExit, match="starts on"):
        Q.main()
