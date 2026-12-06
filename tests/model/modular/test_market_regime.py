"""Modular model: the market regime input (market_stats) and the fixed router fitted on it with the timestamp groups."""

import torch

from nig_timenet_torch.model.cross_coin import RelativeInputs
from nig_timenet_torch.model.modular.experts import GATES
from nig_timenet_torch.model.modular.regime import MarketStats, WindowStats
from nig_timenet_torch.model.modular.settings import RegimeSettings
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, data, fitted


def _grouped(x: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    gid = torch.arange(x.shape[0]) // size
    return torch.cat([x, gid.float()[:, None, None].expand(-1, x.shape[1], 1)], dim=-1), gid


def test_market_stats_are_the_window_stats_of_the_group_mean_and_shared_by_the_group():
    x, _ = data()
    _, gid = _grouped(x, 4)
    market, own = MarketStats(RegimeSettings(), F, None), WindowStats(RegimeSettings(), F, None)
    out = market(x, gid)
    assert torch.allclose(out, own(RelativeInputs()(x, gid)[..., 3 * F:]))
    assert torch.allclose(out[0], out[3]) and not torch.allclose(out[0], out[4])
    assert torch.allclose(market(x, None), own(x))        # no groups: every row is its own market


def test_fixed_router_on_the_market_routes_a_whole_timestamp_to_one_expert():
    model, x, y = fitted("tiny", "fixed3", "market")       # fitted without groups (own windows)
    xg, gid = _grouped(x, 4)
    state = model.fit_state(xg, y)                         # the trainer-agnostic fit: groups from the channel
    assert len(state["router"]["edges"]) == 2
    model.eval()
    top = model.forward_flow(xg).get(GATES, "test").argmax(-1)
    for g in gid.unique():
        assert top[gid == g].unique().numel() == 1


def test_fit_scalers_gives_the_groups_only_to_a_fit_that_takes_them():
    model, x, y = fitted("tiny", "fixed3", "market")
    _, gid = _grouped(x, 8)
    edges_own = model.router.edges.clone()
    fit_scalers(model, x, y, groups=gid)
    assert not torch.allclose(edges_own, model.router.edges)
    plain, x2, y2 = fitted("tiny", "fixed3")               # window_stats: groups are ignored, edges unchanged
    before = plain.router.edges.clone()
    fit_scalers(plain, x2, y2, groups=gid)
    assert torch.allclose(before, plain.router.edges)


def test_vol_bars_makes_the_first_block_the_recent_rms():
    x, _ = data()
    out = WindowStats(RegimeSettings(vol_bars=3), F, None)(x)
    assert torch.allclose(out[:, :F], x[:, -3:].square().mean(1).sqrt())
    assert torch.allclose(WindowStats(RegimeSettings(), F, None)(x)[:, :F], x.std(1, unbiased=False))
