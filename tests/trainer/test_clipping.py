"""trainer/clipping.py: the one-pass branch clipping equals clip_grad_norm_ once per branch."""
import torch

from nig_timenet_torch.trainer.clipping import BranchClipper


def _model_and_grads(seed):
    torch.manual_seed(seed)
    m = torch.nn.ModuleList([torch.nn.Linear(4, 3), torch.nn.Linear(3, 2), torch.nn.Linear(2, 1)])
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 3
    return m


def test_one_pass_equals_the_loop():
    a, b = _model_and_grads(0), _model_and_grads(0)
    a[2].bias.grad = None                                  # a parameter without a gradient
    b[2].bias.grad = None
    branches_a = [list(a[0].parameters()), list(a[1].parameters()), list(a[2].parameters())]
    branches_b = [list(b[0].parameters()), list(b[1].parameters()), list(b[2].parameters())]
    BranchClipper(branches_a)(1.0)
    for ps in branches_b:
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad)


def test_overlapping_branches_fall_back_to_the_loop():
    a, b = _model_and_grads(1), _model_and_grads(1)
    clip = BranchClipper([list(a[0].parameters()) + list(a[1].parameters()), list(a[1].parameters())])
    assert not clip.disjoint
    clip(0.5)
    for ps in ([*b[0].parameters(), *b[1].parameters()], list(b[1].parameters())):
        torch.nn.utils.clip_grad_norm_(ps, 0.5)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
