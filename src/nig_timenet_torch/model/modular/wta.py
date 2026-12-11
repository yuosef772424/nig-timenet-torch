"""Winner-takes-all decision experts

PURPOSE: The decision branch as K decision experts (own tower + 3-logit head each), an optional noise expert and a
    gate (WTADecision); assign_wta puts each row on ONE expert within a capacity band (owner 2026-12-10).
TAGS: winner takes all, experts, noise expert, capacity band, gate, decision head, competitive learning, modular model
PITFALLS: the experts differ by learning only (same inputs); the assignment is made by the payoff term
    (trainer/objectives.py), not here, and has no gradient; the gate reads its inputs detached and learns only from its
    cross-entropy against the assignment; the book reads ``y_close_decision_logits``: the log of the gate-weighted
    mixture of the REAL experts' probabilities (the noise expert's outputs are never in it); assign_wta needs
    cap_min x K <= 1 <= cap_max x K.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.head_parts import DecisionHead
from nig_timenet_torch.model.modular.settings import BayesSettings, TowerSettings
from nig_timenet_torch.model.modular.towers import build_tower

__all__ = ["WTADecision", "assign_wta", "EXPERT_KEY", "GATE_KEY", "NOISE_KEY", "LOGITS_KEY"]

_SPEC = head_spec("decision", "close")
LOGITS_KEY = _SPEC.output_keys["logits"]
EXPERT_KEY = _SPEC.extra_output_keys["expert_logits"]     # (B, K, 3), the real experts
GATE_KEY = _SPEC.extra_output_keys["gate_logits"]         # (B, K + n_noise)
NOISE_KEY = _SPEC.extra_output_keys["noise_logits"]       # (B, 3), only with a noise expert


class WTADecision(nn.Module):
    """K (+ n_noise) decision experts, each Tower -> DecisionHead on the same reads, and a Linear gate on the reads
    (detached). Output: the mixture logits (the book's), the real experts' logits, the gate logits [, the noise
    expert's logits]."""

    def __init__(self, tower: TowerSettings, in_width: int, bayes: BayesSettings, n_experts: int, n_noise: int):
        super().__init__()
        if n_experts < 2 or n_noise not in (0, 1):
            raise ValueError(f"WTADecision: n_experts >= 2 and n_noise in (0, 1), got {n_experts}, {n_noise}")
        self.n_experts, self.n_noise = n_experts, n_noise
        towers, heads = [], []
        for _ in range(n_experts + n_noise):
            t, width = build_tower(tower, in_width, bayes)
            towers.append(t)
            heads.append(DecisionHead(width))
        self.towers, self.heads = nn.ModuleList(towers), nn.ModuleList(heads)
        self.gate = nn.Linear(in_width, n_experts + n_noise)

    def output_keys(self) -> tuple[str, ...]:
        return (LOGITS_KEY, EXPERT_KEY, GATE_KEY) + ((NOISE_KEY,) if self.n_noise else ())

    def forward(self, *inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        all_logits = torch.stack([h(t(*inputs)) for t, h in zip(self.towers, self.heads, strict=True)], dim=1)
        gate = self.gate(torch.cat(inputs, dim=-1).detach())
        k = self.n_experts
        g = torch.softmax(gate[:, :k].to(torch.float32), dim=-1)
        p = torch.softmax(all_logits[:, :k].to(torch.float32), dim=-1)
        mix = torch.log((g.unsqueeze(-1) * p).sum(dim=1).clamp_min(1e-12)).to(all_logits.dtype)
        out = {LOGITS_KEY: mix, EXPERT_KEY: all_logits[:, :k], GATE_KEY: gate}
        if self.n_noise:
            out[NOISE_KEY] = all_logits[:, k]
        return out


def _band(m: int, k: int, cap_min: float, cap_max: float) -> tuple[int, int]:
    lo, hi = int(math.floor(cap_min * m)), int(math.ceil(cap_max * m))
    if lo * k > m or hi * k < m:
        raise ValueError(f"assign_wta: the band [{cap_min}, {cap_max}] cannot hold {m} rows in {k} experts")
    return lo, hi


@torch.no_grad()
def assign_wta(fit: torch.Tensor, cap_min: float, cap_max: float, noise_share: float = 0.0,
               noise_fit: torch.Tensor | None = None) -> torch.Tensor:
    """(B,) int64: each row's expert, 0..K-1, or K (the noise expert) for the ``floor(noise_share x B)`` rows whose
    best ``noise_fit`` (default ``fit``) is the lowest. ``fit`` (B, K): higher is better. Each
    real expert takes between floor(cap_min x m) and ceil(cap_max x m) of the m non-noise rows: first every row takes
    its best expert, an over-full expert keeps the rows it fits best against their next choice and is closed to the
    rest; then an under-full expert takes the rows that cost the least to move, from experts above the floor."""
    b, k = fit.shape
    fit = fit.detach().to(torch.float32)
    out = torch.full((b,), -1, dtype=torch.int64, device=fit.device)
    n_noise = int(math.floor(noise_share * b))
    if n_noise:
        nf = fit if noise_fit is None else noise_fit.detach().to(torch.float32)
        out[torch.topk(nf.max(dim=1).values, n_noise, largest=False).indices] = k
    rows = torch.nonzero(out < 0).flatten()
    f = fit[rows]
    m = len(rows)
    lo, hi = _band(m, k, cap_min, cap_max)
    allowed = torch.ones_like(f, dtype=torch.bool)
    a = f.argmax(dim=1)
    for _ in range(k):
        counts = torch.bincount(a, minlength=k)
        over = torch.nonzero(counts > hi).flatten()
        if len(over) == 0:
            break
        e = int(over[0])
        mine = torch.nonzero(a == e).flatten()
        other = f[mine].masked_fill(~allowed[mine], -math.inf)
        other[:, e] = -math.inf
        regret = f[mine, e] - other.max(dim=1).values
        keep = mine[torch.topk(regret, hi).indices]
        closed = torch.ones(m, dtype=torch.bool, device=f.device)
        closed[keep] = False
        allowed[closed, e] = False
        a = f.masked_fill(~allowed, -math.inf).argmax(dim=1)
    for e in range(k):
        counts = torch.bincount(a, minlength=k)
        need = lo - int(counts[e])
        if need <= 0:
            continue
        surplus = (counts - lo).clamp_min(0)
        surplus[e] = 0
        cand = torch.nonzero(surplus[a] > 0).flatten()
        cost = f[cand, a[cand]] - f[cand, e]
        order = cand[torch.argsort(cost, stable=True)]
        donor = a[order]
        rank = torch.cumsum(F.one_hot(donor, k), dim=0).gather(1, donor[:, None]).flatten() - 1
        take = order[rank < surplus[donor]][:need]
        a[take] = e
    out[rows] = a
    return out
