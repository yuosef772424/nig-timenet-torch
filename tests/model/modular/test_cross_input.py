"""Modular model: the stem's cross input ("relative": each row against the rows of its timestamp group)."""

import torch

from nig_timenet_torch.model.heads import head_spec
from tests.model.modular.helpers import F, T, data, fitted

MU = head_spec("nig_regression", "close").output_keys["mu"]


def _with_groups(x: torch.Tensor, size: int) -> torch.Tensor:
    gid = (torch.arange(x.shape[0]) // size).float()
    return torch.cat([x, gid[:, None, None].expand(-1, x.shape[1], 1)], dim=-1)


def test_the_default_stem_reads_no_group():
    model, x, _ = fitted("tiny")
    assert model._plan[0].reads == ("x",)
    assert "group" not in model.forward_flow(x).names()


def test_relative_reads_peers_of_its_timestamp_only():
    model, x, _ = fitted("tiny", "relative")
    model.eval()
    assert model._plan[0].reads == ("x", "group")
    xg = _with_groups(x, 4)
    base = model(xg)[MU]
    peer = xg.clone()
    peer[1, :, :F] += 1.0                           # row 1 shares row 0's timestamp group
    other = xg.clone()
    other[5, :, :F] += 1.0                          # row 5 is in the next group
    assert not torch.allclose(model(peer)[MU][0], base[0])
    after = model(other)[MU]
    assert torch.allclose(after[:4], base[:4]) and not torch.allclose(after[4:8], base[4:8])


def test_relative_without_a_group_channel_runs_and_a_row_does_not_read_others():
    model, x, _ = fitted("tiny", "relative")
    model.eval()
    out = model(x)[MU]
    x2 = x.clone()
    x2[1] += 1.0
    assert torch.allclose(model(x2)[MU][0], out[0])


def test_relative_trains_one_step():
    model, x, y = fitted("tiny", "relative")
    out = model(_with_groups(x, 4))
    loss = sum(v.float().mean() for v in out.values())
    loss.backward()
    assert model.stem.embed.weight.grad is not None and model.stem.embed.weight.shape[1] == 4 * F * 4
    assert T == x.shape[1] and data()[0].shape == x.shape
