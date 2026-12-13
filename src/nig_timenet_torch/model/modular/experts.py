"""Modular model routers and experts

PURPOSE: Routers (softmax_topk with selection-only load-balancing bias, fixed_regime terciles) and the stacked-weight
    expert block of the modular model; build_expert_stages gives the regime, router and experts stages.
TAGS: experts, router, mixture of experts, top-k, load balancing bias, z-loss, stacked weights, modular model
PITFALLS: every expert is computed for every row (dense einsum) and weighted by the gates, a zero gate adds nothing;
    gates: p = softmax of the unbiased logits over ALL experts, the top-k is selected on logits + bias; top_k 1 uses
    gate = p_e (Switch: the router learns through p, a row's gate is in (0, 1], not 1), top_k > 1 uses p_e / sum of
    the selected p (DeepSeek, rows sum to 1); the balancing bias moves in training mode only and not while the
    router group is frozen; fixed_regime needs
    fit_scalers on TRAIN rows and a tensor x_train (no multi-timeframe dict); a router may read only regime and h
    (detached), anything else raises at build; experts need a tower that reads h.moe (build error otherwise); gate A7
    skips the einsum experts (activation_points lists Linear layers only).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nig_timenet_torch.model.modular.registry import EXPERTS, REGIME_INPUTS, ROUTERS, TRUNK_OBJECTIVES
from nig_timenet_torch.model.modular.settings import ExpertsSettings, ModularSettings, RouterSettings

__all__ = ["ROUTER_READS", "SoftmaxTopK", "FixedRegime", "StackedMLP", "ExpertBlock", "build_expert_stages"]

#: the Flow entries a router may read (it must never see the raw window, a coin id or a time feature)
ROUTER_READS = ("regime", "h")
GATES, LOGITS = "gates", "router_logits"


class _Router(nn.Module):
    """Shared diagnostics: the last forward's gates and selection mask, and the z-loss term."""

    def __init__(self, n_routed: int):
        super().__init__()
        self.n_routed = n_routed
        self._last: tuple[torch.Tensor, torch.Tensor] | None = None
        self._z: torch.Tensor | None = None
        self._acc: dict | None = None

    def bias_values(self) -> list[float]:
        return []

    def extra_loss(self) -> torch.Tensor | None:
        """The z-loss of the last training forward (None in eval mode, with z_loss 0, or before a forward):
        the ModularModel.extra_losses protocol."""
        return self._z if self.training else None

    def _record(self, gates: torch.Tensor, mask: torch.Tensor) -> None:
        """Keep the forward's gates and mask; in eval mode also add them to the sums since ``reset_stats``."""
        self._last = (gates, mask)
        if not self.training:
            top = torch.bincount(gates.argmax(-1), minlength=self.n_routed).double()
            ent = -(gates * torch.log(gates.clamp_min(1e-12))).sum(-1).sum().double()
            acc = self._acc or {"rows": 0, "mask": 0.0, "top": 0.0, "entropy": 0.0}
            self._acc = {"rows": acc["rows"] + gates.shape[0], "mask": acc["mask"] + mask.double().sum(0),
                         "top": acc["top"] + top, "entropy": acc["entropy"] + ent}

    def reset_stats(self) -> None:
        """Forget the eval-mode sums (start a new accumulation window, e.g. one validation pass)."""
        self._acc = None

    def stats(self, accumulated: bool = False) -> dict:
        """Load per expert (share of rows that selected it), mean gate entropy, share of rows whose largest gate is
        the expert, and the current bias values. ``accumulated=False``: the last forward; True: every eval-mode
        forward since ``reset_stats`` (row-weighted, so equal to one pass over the union of the batches); {} if none."""
        if accumulated:
            if self._acc is None:
                return {}
            a = self._acc
            return {"load": [float(v) for v in a["mask"] / a["rows"]], "gate_entropy": float(a["entropy"] / a["rows"]),
                    "row_share": [float(v) for v in a["top"] / a["rows"]], "bias": self.bias_values(),
                    "rows": int(a["rows"])}
        if self._last is None:
            return {}
        gates, mask = self._last
        entropy = -(gates * torch.log(gates.clamp_min(1e-12))).sum(-1).mean()
        top = torch.bincount(gates.argmax(-1), minlength=self.n_routed).double() / gates.shape[0]
        return {"load": [float(v) for v in mask.float().mean(0)], "gate_entropy": float(entropy),
                "row_share": [float(v) for v in top], "bias": self.bias_values()}


class SoftmaxTopK(_Router):
    """Linear(regime [, h.detach()] -> n_routed) logits; top-k SELECTION on logits + bias; gates = softmax of the
    selected (unbiased) logits. Training forward: bias += bias_rate * sign(mean load - load_e) (no gradient)."""

    def __init__(self, s: RouterSettings, n_routed: int, in_width: int):
        super().__init__(n_routed)
        if not 1 <= s.top_k <= n_routed:
            raise ValueError(f"router top_k must be in [1, n_routed = {n_routed}], got {s.top_k}")
        self.top_k, self.bias_rate, self.z_loss = s.top_k, s.bias_rate, s.z_loss
        self.fc = nn.Linear(in_width, n_routed)
        self.register_buffer("bias", torch.zeros(n_routed))

    def bias_values(self) -> list[float]:
        return [float(v) for v in self.bias]

    def forward(self, regime: torch.Tensor, *extra: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.fc(torch.cat([regime, *[e.detach() for e in extra]], dim=-1))
        chosen = (logits.detach() + self.bias).topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter(1, chosen, True)
        p = F.softmax(logits, dim=-1)
        gates = p * mask if self.top_k == 1 else p * mask / (p * mask).sum(-1, keepdim=True)
        self._z = None
        if self.training:
            if self.fc.weight.requires_grad:   # a frozen router (set_trainable) keeps its balancing bias too
                with torch.no_grad():
                    load = mask.float().mean(0)
                    self.bias += self.bias_rate * torch.sign(load.mean() - load)
            if self.z_loss > 0:
                self._z = self.z_loss * torch.logsumexp(logits, dim=-1).square().mean()
        self._record(gates.detach(), mask)
        return {GATES: gates, LOGITS: logits}


class FixedRegime(_Router):
    """Hard one-hot routing by tercile bins of the window std of the first regime channel (column 0 of the regime);
    the two edges are fitted on TRAIN rows (``fit_from_inputs``, called by scalers.fit_scalers)."""

    def __init__(self, s: RouterSettings, n_routed: int, regime: nn.Module):
        super().__init__(n_routed)
        if n_routed != 3:
            raise ValueError(f"fixed_regime routes by terciles: experts.n_routed must be 3, got {n_routed}")
        if s.read_h:
            raise ValueError("fixed_regime reads the regime only: router.read_h must be False")
        object.__setattr__(self, "_regime", regime)   # the regime stage (registered on the model), for the fit
        self.register_buffer("edges", torch.full((2,), float("nan")))

    @torch.no_grad()
    def fit_from_inputs(self, x_train: torch.Tensor, chunk: int = 20_000, groups: torch.Tensor | None = None) -> dict:
        """``groups``: the rows' timestamp ids (a regime input that reads the group, market_stats); the chunks then
        end at group borders so a timestamp's market is computed over all its rows."""
        n = x_train.shape[0]
        if "group" not in getattr(self._regime, "reads_flow", ("x",)):
            dev = self.edges.device                     # the model's device (the TRAIN rows stay on the CPU)
            stat = torch.cat([self._regime(x_train[i:i + chunk].to(dev))[:, 0].cpu() for i in range(0, n, chunk)])
        else:
            if groups is not None and groups.shape[0] != n:
                raise ValueError(f"fixed_regime: {groups.shape[0]} group ids for {n} rows")
            borders = ([0, n] if groups is None else
                       [0, *(torch.nonzero(groups[1:] != groups[:-1]).flatten() + 1).tolist(), n])
            cuts, last = [0], 0
            for b in borders[1:]:
                if b - last >= chunk or b == n:
                    cuts.append(b)
                    last = b
            dev = self.edges.device
            stat = torch.cat([self._regime(x_train[a:b].to(dev), None if groups is None else groups[a:b].to(dev))[:, 0]
                              .cpu() for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
        edges = torch.quantile(stat.double().cpu(), torch.tensor([1 / 3, 2 / 3], dtype=torch.float64))
        if not bool(edges[0] < edges[1]):
            raise ValueError(f"fixed_regime: the tercile edges {edges.tolist()} are not increasing (constant channel?)")
        self.edges.copy_(edges.to(self.edges))
        return {"edges": edges.tolist(), "rows": int(stat.numel())}

    def forward(self, regime: torch.Tensor, *extra: torch.Tensor) -> dict[str, torch.Tensor]:
        if not torch.compiler.is_compiling() and not bool(torch.isfinite(self.edges).all()):
            raise RuntimeError("fixed_regime is not fitted: model.scalers.fit_scalers(model, x_train, y_train) sets "
                               "its tercile edges (run.build does) or load a state_dict that holds them")
        bins = (regime[:, 0:1] > self.edges).sum(dim=-1)
        gates = F.one_hot(bins, self.n_routed).to(regime.dtype)
        self._record(gates.detach(), gates.detach() > 0)
        return {GATES: gates, LOGITS: torch.zeros_like(gates)}


class StackedMLP(nn.Module):
    """``n`` MLPs in stacked weights: W_l (n, in, out), b_l (n, out); h (B, d) -> (B, n, width), every one computed
    for every row. Per layer: einsum, GELU, Dropout (the tower's MLP, ``n`` times)."""

    def __init__(self, n: int, in_width: int, width: int, depth: int, dropout: float):
        super().__init__()
        sizes = [in_width] + [width] * depth
        self.w = nn.ParameterList(nn.Parameter(torch.empty(n, i, o)) for i, o in zip(sizes, sizes[1:], strict=False))
        self.b = nn.ParameterList(nn.Parameter(torch.empty(n, o)) for o in sizes[1:])
        for w, b in zip(self.w, self.b, strict=True):
            bound = 1.0 / math.sqrt(w.shape[1])   # nn.Linear's default range
            nn.init.uniform_(w, -bound, bound)
            nn.init.uniform_(b, -bound, bound)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = h
        for layer, (w, b) in enumerate(zip(self.w, self.b, strict=True)):
            z = (torch.einsum("bi,eio->beo" if layer == 0 else "bei,eio->beo", z, w) + b)
            z = self.drop(F.gelu(z))
        return z


class ExpertBlock(nn.Module):
    """h.moe = h + Linear(mean of the shared experts + sum_e gate_e * routed expert e)."""

    def __init__(self, s: ExpertsSettings, h_width: int):
        super().__init__()
        self.shared = StackedMLP(s.n_shared, h_width, s.width, s.depth, s.dropout) if s.n_shared else None
        self.routed = StackedMLP(s.n_routed, h_width, s.width, s.depth, s.dropout)
        self.proj = nn.Linear(s.width, h_width)

    def forward(self, h: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        mix = (gates.unsqueeze(-1) * self.routed(h)).sum(dim=1)
        if self.shared is not None:
            mix = mix + self.shared(h).mean(dim=1)
        return h + self.proj(mix)


def _softmax_topk(s: RouterSettings, n_routed: int, in_width: int, regime: nn.Module) -> nn.Module:
    return SoftmaxTopK(s, n_routed, in_width)


def _fixed_regime(s: RouterSettings, n_routed: int, in_width: int, regime: nn.Module) -> nn.Module:
    return FixedRegime(s, n_routed, regime)


def _stacked_mlp(s: ExpertsSettings, h_width: int) -> nn.Module:
    return ExpertBlock(s, h_width)


ROUTERS.register("softmax_topk", _softmax_topk, version=1, reads=("regime",),
                 doc="Linear logits, top-k selected with a load-balancing bias, softmax over the selected k")
ROUTERS.register("fixed_regime", _fixed_regime, version=1, reads=("regime",),
                 doc="hard one-hot by tercile bins of the first channel's window std (edges fitted on TRAIN)")
EXPERTS.register("stacked_mlp", _stacked_mlp, version=1,
                 doc="shared + routed MLP experts in stacked weights, dense einsum, residual projection")


def _check_competitive(cfg: ModularSettings, used: dict) -> None:
    """The competitive experts hand B * n rows to the towers: only towers that read h.moe alone can take them."""
    bad = [n for n, s in used.items() if tuple(s.reads) != ("h.moe",)]
    objective = TRUNK_OBJECTIVES.entry(cfg.trunk_objective.kind).meta["head_kind"] is not None
    if bad or cfg.heads.decision or objective or cfg.stem.tail_bars:
        raise ValueError("competitive experts: every tower must read ('h.moe',) only (got others: "
                         f"{bad}), and heads.decision, trunk_objective and stem.tail_bars must be off")


def build_expert_stages(cfg: ModularSettings, n_features: int, scaler: nn.Module | None, h_width: int,
                        ports: dict) -> list[tuple]:
    """The regime, router and experts stages as (name, kind, reads, writes, module) tuples in order; ``ports`` gets the
    new Flow entries (regime, gates, router_logits, h.moe). Empty when ``cfg.experts.n_routed`` is 0."""
    e, r = cfg.experts, cfg.router
    if e.n_routed == 0:
        return []
    tw = cfg.towers
    used = {"mean": tw.mean, "uncertainty": tw.uncertainty, "confidence": tw.confidence}
    if cfg.heads.classification:
        used["classification"] = tw.classification
    if cfg.heads.decision:
        used["decision"] = tw.decision
    reading = [n for n, s in used.items() if "h.moe" in s.reads]
    if not reading:
        raise ValueError("experts.n_routed > 0 but no tower reads 'h.moe', so the experts would get no gradient: set "
                         "towers.<name>.reads = ('h.moe',) for the towers (mean, uncertainty, confidence, "
                         "classification) or add a preset 'moe2' / 'moe4' / 'moe4_dense' / 'fixed3'")
    regime, width = REGIME_INPUTS.get(cfg.regime.kind)(cfg.regime, n_features, scaler)
    reads = tuple(ROUTERS.entry(r.kind).meta["reads"]) + (("h",) if r.read_h else ())
    bad = [n for n in reads if n not in ROUTER_READS]
    if bad:
        raise ValueError(f"router {r.kind!r} reads {bad}: a router may read only {ROUTER_READS}")
    in_width = width + (h_width if r.read_h else 0)
    competitive = bool(ROUTERS.entry(r.kind).meta.get("competitive", False))
    if competitive:
        _check_competitive(cfg, used)
    router = ROUTERS.get(r.kind)(r, e.n_routed, in_width, regime)
    experts = EXPERTS.get("competitive_mlp" if competitive else "stacked_mlp")(e, h_width)
    ports.update({"regime": (2, width), GATES: (2, e.n_routed), LOGITS: (2, e.n_routed), "h.moe": (2, h_width)})
    return [("regime", cfg.regime.kind, tuple(REGIME_INPUTS.entry(cfg.regime.kind).meta["reads"]), ("regime",), regime),
            ("router", r.kind, reads, (GATES, LOGITS), router),
            ("experts", "stacked_mlp", ("h", GATES), ("h.moe",), experts)]
