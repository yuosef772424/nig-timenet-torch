"""Round ARCH (lab/arch): the arms and the loss of the fast trainer agree with the parts they stand for."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

LAB = Path(__file__).parents[2] / "lab"
sys.path[:0] = [str(LAB / "arch"), str(LAB / "xs")]
import arch_nets as N  # noqa: E402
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
        p = net(N.blocks(x, g, n), g, n)
        order = torch.randperm(len(g))
        q = net(N.blocks(x[order], g[order], n), g[order], n)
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
