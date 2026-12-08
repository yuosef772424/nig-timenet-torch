"""The compiled forward + loss must allow the epoch diagnostics' repeated gradients (retain_graph=True)."""
import pytest
import torch

from nig_timenet_torch.workflow.flat_run import compile_losses


@pytest.mark.slow
def test_compiled_loss_allows_retained_graph_gradients():
    lin = torch.nn.Linear(8, 8)
    loss_fn = compile_losses(lambda x: (lin(x).tanh() ** 2).sum(), "default")
    loss = loss_fn(torch.randn(16, 8))
    g1 = torch.autograd.grad(loss, [lin.weight], retain_graph=True)[0]      # as trainer/trace.py takes them
    g2 = torch.autograd.grad(loss * 2.0, [lin.weight], retain_graph=True)[0]
    loss.backward()
    assert torch.allclose(2 * g1, g2) and torch.allclose(lin.weight.grad, g1)
