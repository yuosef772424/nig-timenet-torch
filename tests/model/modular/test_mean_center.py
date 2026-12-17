"""heads.mean_center (2026-12-17, balance-collapse-003): "group_median" puts every NIG mean relative to its
timestamp's median, in training and inference; "none" is today's model."""

import pytest
import torch

from nig_timenet_torch.model.cross_coin import group_median_center
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.settings import HeadSettings
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, T, data

MU = head_spec("nig_regression", "close").output_keys["mu"]


def _with_groups(x: torch.Tensor, groups: list[int]) -> torch.Tensor:
    g = torch.as_tensor(groups, dtype=x.dtype).view(-1, 1, 1).expand(len(x), x.shape[1], 1)
    return torch.cat([x, g], dim=-1)


def _model(**over):
    torch.manual_seed(0)
    m = build_modular(T, F, preset=("tiny",), overrides=over)
    x, y = data()
    fit_scalers(m, x, y)
    return m, x


def test_group_median_center_zeroes_each_groups_median_and_ignores_a_common_shift():
    v = torch.tensor([1.0, 4.0, 2.0, 10.0, 0.0, -3.0, 7.0])
    g = torch.tensor([5, 5, 5, 9, 9, 9, 9])
    c = group_median_center(v, g)
    assert c[:3].median() == 0 and torch.allclose(c, group_median_center(v + torch.tensor([3.0] * 3 + [-8.0] * 4), g))
    v.requires_grad_(True)
    group_median_center(v, g).sum().backward()
    assert v.grad is not None and torch.isfinite(v.grad).all()


def test_centred_model_has_a_zero_median_mean_in_every_timestamp():
    m, x = _model(**{"heads.mean_center": "group_median"})
    groups = [i % 3 for i in range(len(x))]
    with torch.no_grad():
        out = m.eval()(_with_groups(x, groups))
    g = torch.as_tensor(groups)
    for t in ("close", "high", "low"):
        mu = out[head_spec("nig_regression", t).output_keys["mu"]].reshape(-1)
        assert all(abs(float(mu[g == k].median())) < 1e-6 for k in range(3))


def test_default_is_todays_model_and_the_centred_model_needs_the_timestamp_channel():
    a, x = _model()
    b, _ = _model(**{"heads.mean_center": "none"})
    with torch.no_grad():
        assert torch.equal(a.eval()(x)[MU], b.eval()(x)[MU])
    c, _ = _model(**{"heads.mean_center": "group_median"})
    with pytest.raises(ValueError, match="timestamp channel"):
        c.eval()(x)
    with pytest.raises(ValueError, match="mean_center"):
        HeadSettings(mean_center="mean")
