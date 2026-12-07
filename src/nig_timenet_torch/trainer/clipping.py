"""Per-branch gradient clipping in one pass

PURPOSE: Clip each branch's gradients to its own global norm, as ``clip_grad_norm_`` once per branch does, but with
    one foreach norm over every gradient and one foreach multiply per branch.
TAGS: grad clip, clip_grad_norm, branch clipping, foreach, speed
PITFALLS: the one-pass form equals the per-branch loop only when no parameter is in two branches; with an overlap the
    loop's order matters, so it falls back to the loop.

Speed plan (`docs/audit/2026-12-07-speed/PLAN.md`): a branched step clipped 14 branches with 14 separate
``clip_grad_norm_`` calls (about 7 ops each).
"""

import torch


class BranchClipper:
    """Callable ``(max_norm)``: scales each branch's gradients by min(1, max_norm / (norm + 1e-6))."""

    def __init__(self, branches: list[list[torch.nn.Parameter]]):
        self.branches = branches
        flat = [p for b in branches for p in b]
        self.disjoint = len({id(p) for p in flat}) == len(flat)
        self._key, self._plan = None, None

    def _make_plan(self, present):
        owner = [i for i, b in enumerate(self.branches) for p in b if p.grad is not None]
        dev = present[0].device
        idx = torch.tensor(owner, device=dev)
        per = [[p for p in b if p.grad is not None] for b in self.branches]
        return idx, per

    def __call__(self, max_norm: float) -> None:
        if not self.disjoint:
            for params in self.branches:
                torch.nn.utils.clip_grad_norm_(params, max_norm)
            return
        key = tuple(p.grad is not None for b in self.branches for p in b)
        grads = [p.grad for b in self.branches for p in b if p.grad is not None]
        if not grads:
            return
        if key != self._key:
            self._key, self._plan = key, self._make_plan(grads)
        idx, per = self._plan
        norms = torch.stack(torch._foreach_norm(grads)).to(torch.float32)
        total = torch.zeros(len(self.branches), device=norms.device).index_add_(0, idx, norms.square()).sqrt()
        coef = (max_norm / (total + 1e-6)).clamp(max=1.0)
        for i, params in enumerate(per):
            if params:
                torch._foreach_mul_([p.grad for p in params], coef[i].to(params[0].grad.dtype))
