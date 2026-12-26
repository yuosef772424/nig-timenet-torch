"""Round LOSS080, part G: the term by hand. ``PYTHONPATH=src:lab/xs python lab/xs/panel_own_check.py``"""
import torch
from panel_own import X, xs_loss

torch.manual_seed(0)
gid = torch.arange(5).repeat_interleave(100)
y = 0.1 * torch.randn(500) + 0.05 * torch.randn(5)[gid]
rank, own = X.CROSS_SECTION_LOSSES["rank_ic"], X.CROSS_SECTION_LOSSES["rank_ic_own"]
shift = 0.05 * torch.randn(5)[gid]
for name, mu in {"truth": y, "truth, market moved": y + shift, "zero": 0 * y}.items():
    print(f"{name:20s} rank {rank(mu, y, gid):.4f} own {own(mu, y, gid):.4f}")
assert abs(rank(y, y, gid) - rank(y + shift, y, gid)) < 1e-5 and own(y + shift, y, gid) > own(y, y, gid) + 0.05
order = torch.randperm(500)
assert abs(own(y + shift, y, gid) - own((y + shift)[order], y[order], gid[order])) < 1e-5
mu = (0 * y).requires_grad_()
own(mu, y, gid).backward()
print("gradient on the moments' level follows the market:", torch.stack([mu.grad[gid == g].mean() * y[gid == g].mean() < 0 for g in range(5)]).tolist())
