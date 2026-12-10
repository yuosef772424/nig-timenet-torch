"""Modular model competitive experts

PURPOSE: Winner-take-all training of the routed experts (owner 2026-12-09): every expert runs on every row, the row
    trains only the expert with the lowest loss, the router is trained to name that winner, a handicap spreads the rows.
TAGS: competitive experts, winner take all, router supervision, load balance handicap, mixture of experts,
    hard assignment
PITFALLS: needs the trainer to call begin_competition(true values keyed by the mean's output name) before the
    forward (Trainer.train_step does); without it the router's own argmax picks the expert, no router loss exists;
    the experts stage returns B * n rows (every expert on every row) so every tower must read only "h.moe" (build
    error otherwise; no decision head, no trunk objective, no x.tail); the winner is argmin over the rows' criterion
    (NIG NLL; kind competitive_abs: |y - mu| / mean |y|) of the assign target (close, else the first target) plus a
    per-expert handicap, all detached; the handicap moves in training only: handicap += bias_rate * sign(win share -
    1 / n), bias_rate 0 = no balancing; eval uses the router's argmax (hard top-1); the shared expert is NOT used
    (it would be the same for every expert).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.experts import GATES, LOGITS, ExpertBlock, _Router
from nig_timenet_torch.model.modular.registry import EXPERTS, ROUTERS
from nig_timenet_torch.model.modular.settings import ExpertsSettings, RouterSettings

__all__ = ["nig_nll_rows", "CompetitiveRouter", "CompetitiveExperts"]

#: the head whose NLL decides the winner when it is among the targets
ASSIGN_TARGET = "close"


def nig_nll_rows(error: torch.Tensor, nu: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """The per-row NIG negative log likelihood of trainer/tasks.py::evidential_task_loss (its ``nig_base``), float32."""
    error, nu, alpha, beta = (t.to(torch.float32) for t in (error, nu, alpha, beta))
    omega = torch.clamp_min(2.0 * beta * (1.0 + nu), 1e-6)
    nu = torch.clamp_min(nu, 1e-6)
    alpha = torch.clamp_min(alpha, 1.0)
    return (0.5 * torch.log(math.pi / nu) - alpha * torch.log(omega)
            + (alpha + 0.5) * torch.log(nu * error.square() + omega) + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))


def nll_criterion(error, nu, alpha, beta, y):
    """Winner score 1: the row's NIG NLL (the trained loss)."""
    return nig_nll_rows(error, nu, alpha, beta)


def abs_error_criterion(error, nu, alpha, beta, y):
    """Winner score 2: |error| of the mean over the batch's mean |y| (sd-free, order 1); the sd heads play no part."""
    return error.abs().to(torch.float32) / y.abs().mean().clamp_min(1e-12)


class CompetitiveRouter(_Router):
    """Linear(regime [, h.detach()] -> n logits). ``forward`` gives the router's own one-hot choice; ``select``
    (called by the model after the heads) picks the winner of the batch's rows in training and returns the winner's
    outputs."""

    competitive = True

    def __init__(self, s: RouterSettings, n_routed: int, in_width: int, criterion):
        super().__init__(n_routed)
        self.criterion = criterion
        if n_routed < 2:
            raise ValueError(f"the competitive router needs experts.n_routed >= 2, got {n_routed}")
        self.rate = s.bias_rate
        self.fc = nn.Linear(in_width, n_routed)
        self.register_buffer("handicap", torch.zeros(n_routed))
        self._logits: torch.Tensor | None = None
        self._ce: torch.Tensor | None = None
        self._targets: dict[str, torch.Tensor] | None = None
        self._agree: float | None = None
        self._wins: torch.Tensor | None = None

    def bias_values(self) -> list[float]:
        return [float(v) for v in self.handicap]

    def begin(self, targets: dict[str, torch.Tensor]) -> None:
        """The batch's true values keyed by the mean's output name (label units); the next training forward assigns
        the winners."""
        self._targets = targets

    def end(self) -> None:
        self._targets = None

    def forward(self, regime: torch.Tensor, *extra: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.fc(torch.cat([regime, *[e.detach() for e in extra]], dim=-1))
        self._logits = logits
        gates = F.one_hot(logits.detach().argmax(-1), self.n_routed).to(logits.dtype)
        return {GATES: gates, LOGITS: logits}

    def extra_loss(self) -> torch.Tensor | None:
        """Cross entropy of the router's logits against the winners of the last training forward (None otherwise)."""
        return self._ce if self.training else None

    def stats(self, accumulated: bool = False) -> dict:
        out = super().stats(accumulated)
        if out and not accumulated and self._agree is not None:
            out["winner_agree"] = self._agree
            out["win_share"] = [float(v) for v in self._wins]
        return out

    def _assign_key(self, keys: dict[str, dict[str, str]]) -> str:
        return ASSIGN_TARGET if ASSIGN_TARGET in keys else next(iter(keys))

    def select(self, out: dict[str, torch.Tensor], n: int, targets: list[str]) -> dict[str, torch.Tensor]:
        """``out``: the heads' outputs of the n * E rows (row-major: row r, expert e at r * E + e). Training with the
        batch's targets: winner = argmin(NLL + handicap), the handicap then moves, the router's CE is kept; else the
        router's argmax. Returns the winner's outputs, one row per input row."""
        e_n = self.n_routed
        logits = self._logits
        if logits is None or logits.shape[0] != n:
            raise RuntimeError("CompetitiveRouter.select: the router has not run on these rows")
        self._ce = None
        view = {k: v.reshape(n, e_n, *v.shape[1:]) for k, v in out.items()}
        chosen = logits.detach().argmax(-1)
        if self.training and self._targets:
            keys = {t: head_spec("nig_regression", t).output_keys for t in targets}
            t = self._assign_key(keys)
            k = keys[t]
            if k["mu"] not in self._targets:
                raise KeyError(f"competitive experts: no true values for the assign target {t!r} ({k['mu']!r}); have "
                               f"{list(self._targets)}")
            mu, nu, alpha, beta = (view[k[r]].reshape(n, e_n) for r in ("mu", "nu", "alpha", "beta"))
            y = self._targets[k["mu"]].reshape(n, 1).to(torch.float32)
            with torch.no_grad():
                score = self.criterion(y - mu.detach().to(torch.float32), nu.detach(), alpha.detach(), beta.detach(), y)
                winner = (score + self.handicap).argmin(-1)
                share = torch.bincount(winner, minlength=e_n).to(torch.float32) / n
                self._wins = share
                self._agree = float((winner == chosen).float().mean())
                if self.rate > 0:
                    self.handicap += self.rate * torch.sign(share - 1.0 / e_n)
            self._ce = F.cross_entropy(logits, winner)
            picked = winner
        else:
            picked = chosen
        self._record(F.one_hot(picked, e_n).to(torch.float32), F.one_hot(picked, e_n) > 0)
        rows = torch.arange(n, device=picked.device)
        return {k: v[rows, picked] for k, v in view.items()}


class CompetitiveExperts(ExpertBlock):
    """h.moe of every expert: h + Linear(routed expert e (h)), all n experts for every row: (B * n, d), row-major.
    The shared experts of ExpertBlock are not built."""

    def __init__(self, s: ExpertsSettings, h_width: int):
        if s.n_shared:
            raise ValueError("competitive experts have no shared expert: set experts.n_shared to 0")
        super().__init__(s, h_width)

    def forward(self, h: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        per_expert = h.unsqueeze(1) + self.proj(self.routed(h))
        return per_expert.reshape(-1, per_expert.shape[-1])


def _competitive_router(s: RouterSettings, n_routed: int, in_width: int, regime: nn.Module) -> nn.Module:
    return CompetitiveRouter(s, n_routed, in_width, nll_criterion)


def _competitive_abs_router(s: RouterSettings, n_routed: int, in_width: int, regime: nn.Module) -> nn.Module:
    return CompetitiveRouter(s, n_routed, in_width, abs_error_criterion)


def _competitive_experts(s: ExpertsSettings, h_width: int) -> nn.Module:
    return CompetitiveExperts(s, h_width)


ROUTERS.register("competitive", _competitive_router, version=1, reads=("regime",), competitive=True,
                 doc="winner-take-all: the lowest-loss expert trains on the row, the router learns the winner")
ROUTERS.register("competitive_abs", _competitive_abs_router, version=1, reads=("regime",), competitive=True,
                 doc="winner-take-all as competitive, the winner = the smallest |y - mu| of the close head (sd-free)")
EXPERTS.register("competitive_mlp", _competitive_experts, version=1,
                 doc="every routed expert on every row, (B * n, d) rows out; used with the competitive router")
