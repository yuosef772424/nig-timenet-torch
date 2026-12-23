"""Modular model assembly

PURPOSE: ModularModel and build_modular: stages stem -> trunk -> towers -> heads (+ decision, trunk objective) built
    from a ModularSettings (widths inferred, a missing Flow input raises naming the stage), run through a Flow.
TAGS: modular model, assembly, stages, flow, build pass, describe, param groups, per target, decision, architecture
PITFALLS: towers.split per_target builds towers.<group>.<target> (ModuleDict nesting: model.towers["mean"]["close"]) and
    param groups heads.<kind>.<target>; heads.decision adds towers.decision + heads.decision (output
    y_close_decision_logits (B, 3)); trunk_objective.reads_h "h.moe" needs the experts on. The model needs
    scalers.fit_scalers on TRAIN rows before its first forward (input scaler and label scale); activation_points
    lists the Linear layers of Sequential blocks that feed a GELU (the transformer's own feed-forward
    is left out: its fused eval path skips forward hooks); head_kind kwargs other than binary classification raise.

Model interface for trainers (a trainer needs nothing else; docs/model_plugin_howto.md): ``forward(x)`` -> the
HEAD_REGISTRY-named output dict; ``extra_losses()`` {module: scalar} from any submodule with ``extra_loss()``;
``param_groups()`` {group: parameters}, a partition; ``set_trainable(groups | "all")`` / ``trainable_groups()``;
``fit_state(x_train, y_train)``; ``aux_kinds`` / ``aux_options``. ``regularization_loss()`` is only today's Trainer's
adapter (the sum of ``extra_losses()``).
"""

from dataclasses import dataclass, replace

import torch
from torch import nn

from nig_timenet_torch.model.cross_coin import group_median_center, split_group
from nig_timenet_torch.model.heads import class_head_kind, head_spec, head_width, kinds_with_task
from nig_timenet_torch.model.modular import (  # noqa: F401  (they register their components)
    competition,
    experts,
    objectives,
    regime,
    stems,
    towers,
    trunks,
)
from nig_timenet_torch.model.modular.flow import Flow
from nig_timenet_torch.model.modular.head_parts import DecisionHead, Heads
from nig_timenet_torch.model.modular.presets import preset as settings_preset
from nig_timenet_torch.model.modular.registry import STEMS, TRUNK_OBJECTIVES, TRUNKS
from nig_timenet_torch.model.modular.settings import MEAN_CENTERS, ModularSettings
from nig_timenet_torch.model.modular.stems import TailInput
from nig_timenet_torch.model.modular.towers import build_tower
from nig_timenet_torch.model.modular.wta import WTADecision

__all__ = ["ModularModel", "build_modular", "Stage"]


@dataclass
class Stage:
    """One step of the forward pass: reads Flow entries, writes Flow entries; ``module`` is registered on the model."""
    name: str
    kind: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    module: nn.Module
    trunk_grad: float | None = None


def _widths(stage: str, reads: tuple[str, ...], ports: dict[str, tuple[int, int]]) -> list[tuple[int, int]]:
    missing = [r for r in reads if r not in ports]
    if missing:
        raise KeyError(f"stage {stage!r} reads {missing}, which no earlier stage writes; available: {list(ports)}")
    return [ports[r] for r in reads]


def _tower_stage(name: str, s, ports: dict, bayes) -> Stage:
    stage = f"towers.{name}"
    shapes = _widths(stage, s.reads, ports)
    if any(rank != 2 for rank, _ in shapes):
        raise ValueError(f"stage {stage!r} reads {s.reads} with ranks {[r for r, _ in shapes]}: a tower reads "
                         "(B, width) entries only")
    module, width = build_tower(s, sum(w for _, w in shapes), bayes)
    ports[f"z.{name}"] = (2, width)
    return Stage(stage, s.kind, tuple(s.reads), (f"z.{name}",), module, s.trunk_grad)


def _tower_settings(cfg: ModularSettings, name: str, wanted: dict):
    """The group's TowerSettings; with towers.trunk_targets a tower of another target sends no gradient to the trunk."""
    group, _, target = name.partition(".")
    s = wanted[group]
    only = cfg.towers.trunk_targets
    return s if only is None or not target or target in only else replace(s, trunk_grad=0.0)


def build_plan(cfg: ModularSettings, seq_len: int, n_features: int) -> list[Stage]:
    """The build pass: stages in the fixed order stem -> trunk -> towers -> heads with their widths inferred."""
    ports: dict[str, tuple[int, int]] = {"x": (3, n_features)}
    stem, d_model = STEMS.get(cfg.stem.kind)(cfg.stem, n_features, seq_len)
    ports["tokens"] = (3, d_model)
    trunk, d_h = TRUNKS.get(cfg.trunk.kind)(cfg.trunk, d_model, stem.n_tokens)
    ports["h"] = (2, d_h)
    plan = [Stage("stem", cfg.stem.kind, ("x", "group") if stem.reads_group else ("x",), ("tokens",), stem),
            Stage("trunk", cfg.trunk.kind, ("tokens",), ("h",), trunk)]
    if cfg.stem.tail_bars:
        tail = TailInput(stem, cfg.stem.tail_bars, n_features, cfg.stem)
        ports["x.tail"] = (2, tail.width)
        plan.append(Stage("tail", "tail", ("x", "group") if stem.reads_group else ("x",), ("x.tail",), tail))
    plan += [Stage(*a) for a in experts.build_expert_stages(cfg, n_features, stem.input_scaler, d_h, ports)]
    t = cfg.towers
    wanted = {"mean": t.mean, "uncertainty": t.uncertainty, "confidence": t.confidence}   # Heads.forward's order
    if cfg.heads.classification:
        wanted["classification"] = t.classification
    used = list(wanted)
    per_target = t.split == "per_target"
    names = [f"{n}.{tg}" if per_target else n for n in used for tg in (cfg.heads.targets if per_target else (None,))]
    plan += [_tower_stage(n, _tower_settings(cfg, n, wanted), ports, cfg.bayes) for n in names]
    heads = Heads({n: ports[f"z.{names[i * (len(names) // len(used))]}"][1] for i, n in enumerate(used)},
                  cfg.heads, cfg.bayes, per_target)
    plan.append(Stage("heads", "nig", tuple(f"z.{n}" for n in names), tuple(heads.output_names()), heads))
    objective = _objective_stage(cfg, seq_len, n_features, ports, stem)
    return plan + _decision_stages(cfg, ports) + ([objective] if objective is not None else [])


def _decision_stages(cfg: ModularSettings, ports: dict) -> list[Stage]:
    """The decision branch (heads.decision): its own tower (reads towers.decision.reads, trunk_grad 0 by default) and a
    3-logit head; built after the objective so every other module is initialised exactly as without it."""
    if not cfg.heads.decision:
        return []
    if cfg.wta.n_experts:      # winner-takes-all decision experts (wta.py): one stage, the towers inside it
        s = cfg.towers.decision
        shapes = _widths("heads.decision", s.reads, ports)
        module = WTADecision(s, sum(w for _, w in shapes), cfg.bayes, cfg.wta.n_experts, cfg.wta.n_noise)
        return [Stage("heads.decision", "wta", tuple(s.reads), module.output_keys(), module)]
    tower = _tower_stage("decision", cfg.towers.decision, ports, cfg.bayes)
    head = DecisionHead(ports["z.decision"][1])
    keys = tuple(head_spec("decision", "close").output_keys.values())
    return [tower, Stage("heads.decision", "decision", ("z.decision",), keys, head)]


def _objective_stage(cfg: ModularSettings, seq_len: int, n_features: int, ports: dict, stem) -> Stage | None:
    """The trunk's own objective (registry.TRUNK_OBJECTIVES), built after the heads so every other module is
    initialised exactly as without it; None for kind "none"."""
    o = cfg.trunk_objective
    if TRUNK_OBJECTIVES.entry(o.kind).meta["head_kind"] is not None and o.reads_h not in ports:
        raise ValueError(f"trunk_objective.reads_h {o.reads_h!r} is not written by any stage (have {list(ports)}): "
                         "'h.moe' needs experts.n_routed > 0")
    d_h = ports[o.reads_h][1]
    module = TRUNK_OBJECTIVES.get(o.kind)(o, seq_len, n_features, d_h, getattr(stem, "input_scaler", None))
    if module is None:
        return None
    if o.target not in cfg.heads.targets:
        raise ValueError(f"trunk_objective.target {o.target!r} is not among heads.targets {cfg.heads.targets}")
    return Stage("trunk_objective", o.kind, ("x", o.reads_h), tuple(module.keys.values()), module)


class ModularModel(nn.Module):
    """x (B, T, F) -> the HEAD_REGISTRY-named output dict, through a Flow of named tensors."""

    @property
    def default_probe_points(self) -> tuple[str, ...]:
        mean = f"towers.mean.{self.nig_targets[0]}" if self.settings.towers.split == "per_target" else "towers.mean"
        return ("stem", "trunk", mean)

    def __init__(self, settings: ModularSettings, seq_len: int, n_features: int):
        super().__init__()
        self.settings, self.n_features = settings, n_features
        self.nig_targets = list(settings.heads.targets)
        self.head_specs = {t: head_spec("nig_regression", t) for t in self.nig_targets}   # read by model.taps / scalers
        plan = build_plan(settings, seq_len, n_features)
        by_name = {s.name: s for s in plan}
        self.stem, self.trunk, self.heads = by_name["stem"].module, by_name["trunk"].module, by_name["heads"].module
        self.towers = nn.ModuleDict()
        for n, s in by_name.items():   # "towers.mean" -> ["mean"]; per_target "towers.mean.close" -> ["mean"]["close"]
            if n.startswith("towers."):
                group, _, target = n.removeprefix("towers.").partition(".")
                if target:
                    self.towers[group] = self.towers[group] if group in self.towers else nn.ModuleDict()
                    self.towers[group][target] = s.module
                else:
                    self.towers[group] = s.module
        self.decision_head = by_name["heads.decision"].module if "heads.decision" in by_name else None
        self.regime, self.router, self.experts = (by_name[n].module if n in by_name else None
                                                  for n in ("regime", "router", "experts"))
        self._plan = plan
        self._competitive = bool(getattr(self.router, "competitive", False))
        self._reads_group = any("group" in st.reads for st in plan)
        self.trunk_objective = by_name["trunk_objective"].module if "trunk_objective" in by_name else None
        self._output_stages = ([by_name["heads"]] + ([by_name["heads.decision"]] if self.decision_head else [])
                               + ([by_name["trunk_objective"]] if self.trunk_objective else []))

    def forward_flow(self, x: torch.Tensor) -> Flow:
        """Run every stage; the Flow holds every intermediate (x, tokens, h, z.<tower>, the outputs)."""
        flow = Flow()
        x, group = split_group(x, self.n_features)   # boundary adapter: the cross-section run's timestamp channel
        flow.put("x", x)
        if self._reads_group:                         # stem.cross_input / market_stats: the rows' timestamp ids
            flow.put("group", group)                  # (None = no group channel: every row is its own group)
        for st in self._plan:
            out = st.module(*[flow.get(r, st.name) for r in st.reads])
            for k, v in (out.items() if isinstance(out, dict) else [(st.writes[0], out)]):
                flow.put(k, v)
        return flow

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        flow = self.forward_flow(x)
        out = {k: flow.get(k, "output") for st in self._output_stages for k in st.writes}
        if self.settings.heads.mean_center != MEAN_CENTERS[0]:     # group_median: no market level in the means
            group = split_group(x, self.n_features)[1]
            if group is None:
                raise ValueError("heads.mean_center 'group_median' needs the timestamp channel (split.cross_section)")
            for t in self.nig_targets:
                key = head_spec("nig_regression", t).output_keys["mu"]
                out[key] = group_median_center(out[key], group)
        return self.router.select(out, x.shape[0], self.nig_targets) if self._competitive else out

    def begin_competition(self, targets: dict[str, torch.Tensor]) -> None:
        """Competitive experts: the batch's true values per target for the next training forward (no-op otherwise)."""
        if self._competitive:
            self.router.begin(targets)

    def end_competition(self) -> None:
        if self._competitive:
            self.router.end()

    @property
    def aux_kinds(self) -> dict[str, list[str]]:
        """{target: [auxiliary head kind]} of the trunk objective (the trainer adds its loss; {} = none)."""
        kind = TRUNK_OBJECTIVES.entry(self.settings.trunk_objective.kind).meta["head_kind"]
        return {} if kind is None else {self.settings.trunk_objective.target: [kind]}

    @property
    def aux_options(self) -> dict[str, dict]:
        """{head kind: loss options} the objective's settings give the trainer config (trainer_config reads it)."""
        return {k: {"eps": self.settings.trunk_objective.eps} for ks in self.aux_kinds.values() for k in ks}

    def head_modules(self) -> dict[str, nn.Module]:
        """{target: EvidenceHead}: the NIG floors (eval/nig_floor.py) are read from these."""
        return dict(self.heads.evidence.items())

    @property
    def activation_points(self) -> tuple[str, ...]:
        """Linear layers whose output feeds a GELU / ReLU inside a Sequential (gate A7)."""
        points = []
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Sequential):
                kids = list(mod.named_children())
                points += [f"{name}.{a}" if name else a for (a, m), (_, nxt) in zip(kids, kids[1:], strict=False)
                           if isinstance(m, nn.Linear) and isinstance(nxt, (nn.GELU, nn.ReLU))]
        return tuple(points)

    def extra_losses(self) -> dict[str, torch.Tensor]:
        """Trainer-agnostic: {module name: scalar} of every submodule (any depth) whose ``extra_loss()`` returns a
        tensor (None = nothing to add this step). The trainer adds the values to its loss with whatever weights it
        likes; a module that has a loss of its own (router z-loss, a Bayesian layer's KL / n_train) only defines it."""
        out = {}
        for name, mod in self.named_modules():
            fn = getattr(mod, "extra_loss", None)
            value = fn() if callable(fn) else None
            if value is not None:
                out[name] = value
        return out

    def regularization_loss(self) -> torch.Tensor:
        """Adapter of today's Trainer: the sum of ``extra_losses()`` (a zero scalar when there are none)."""
        losses = list(self.extra_losses().values())
        return sum(losses[1:], losses[0]) if losses else torch.zeros((), device=next(self.parameters()).device)

    def param_groups(self) -> dict[str, list[nn.Parameter]]:
        """{group: parameters} (only groups that exist): stem, trunk, regime, router, experts, towers.<name>,
        heads.mean / heads.evidence / heads.confidence / heads.classification, trunk_objective; with towers.split
        per_target the towers and heads are per target (towers.<name>.<target>, heads.<kind>.<target>); with
        heads.decision also towers.decision and heads.decision. Every parameter of the model is in exactly one group
        (a parameter in none raises)."""
        mods = {"stem": self.stem, "trunk": self.trunk, "regime": self.regime, "router": self.router,
                "experts": self.experts}
        for n, m in self.towers.items():
            if isinstance(m, nn.ModuleDict):
                mods.update({f"towers.{n}.{t}": tm for t, tm in m.items()})
            else:
                mods[f"towers.{n}"] = m
        heads = {"mean": self.heads.mean, "evidence": self.heads.evidence, "confidence": self.heads.confidence,
                 "classification": self.heads.classes}
        for kind, m in heads.items():
            if self.heads.per_target:
                mods.update({f"heads.{kind}.{t}": tm for t, tm in m.items()})
            else:
                mods[f"heads.{kind}"] = m
        mods["heads.decision"], mods["trunk_objective"] = self.decision_head, self.trunk_objective
        groups = {n: list(m.parameters()) for n, m in mods.items() if m is not None}
        groups = {n: ps for n, ps in groups.items() if ps}
        grouped = {id(p) for ps in groups.values() for p in ps}
        missing = [n for n, p in self.named_parameters() if id(p) not in grouped]
        if missing:
            raise RuntimeError(f"parameters in no group: {missing}")
        return groups

    def set_trainable(self, groups) -> None:
        """requires_grad True for the named ``param_groups`` (or "all"), False for every other parameter."""
        known = self.param_groups()
        names = list(known) if groups == "all" else list(groups)
        unknown = [g for g in names if g not in known]
        if unknown:
            raise KeyError(f"unknown parameter group(s) {unknown}; known: {list(known)}")
        for g, ps in known.items():
            for p in ps:
                p.requires_grad_(g in names)

    def trainable_groups(self) -> list[str]:
        """The groups whose parameters all require grad."""
        return [g for g, ps in self.param_groups().items() if all(p.requires_grad for p in ps)]

    def fit_state(self, x_train, y_train: dict) -> dict:
        """The one call a trainer makes before its first step: fit every train-fitted state (scalers.fit_scalers)."""
        from nig_timenet_torch.model.scalers import fit_scalers
        if isinstance(x_train, torch.Tensor):           # a cross-section input: its timestamp channel is the groups
            x_train, groups = split_group(x_train, self.n_features)
            return fit_scalers(self, x_train, y_train, groups=groups)
        return fit_scalers(self, x_train, y_train)

    def router_stats(self, accumulated: bool = False) -> dict:
        """The router's diagnostics (load per expert, gate entropy, row share, bias); {} without experts.
        ``accumulated=False``: the last forward; True: all eval-mode forwards since ``reset_router_stats()`` (a whole
        evaluation pass over many batches)."""
        return {} if self.router is None else self.router.stats(accumulated)

    def reset_router_stats(self) -> None:
        """Start a new accumulation window of ``router_stats(accumulated=True)`` (no-op without experts)."""
        if self.router is not None:
            self.router.reset_stats()

    def describe(self) -> list[dict]:
        """One row per stage: stage, kind, reads, writes, n_params, trunk_grad."""
        return [{"stage": s.name, "kind": s.kind, "reads": list(s.reads), "writes": list(s.writes),
                 "n_params": sum(p.numel() for p in s.module.parameters()), "trunk_grad": s.trunk_grad}
                for s in self._plan]


def _classification_flag(targets: tuple[str, ...], head_types: dict) -> bool:
    """True when every target lists a binary classification head, False when none does; any other head kind raises."""
    flags = []
    for t in targets:
        kinds = list(head_types.get(t, []))
        evidential, cls = kinds_with_task(kinds, "evidential"), class_head_kind(kinds, t)
        other = [k for k in kinds if k not in evidential and k != cls]
        if cls is not None and head_width(cls, 2) != 1:
            other.append(cls)
        if other:
            raise NotImplementedError(f"modular builds nig_regression and binary classification heads only; "
                                      f"{t!r} lists {other}")
        if len(evidential) != 1:
            raise NotImplementedError(f"modular builds one evidential head for every target; {t!r} lists {kinds}")
        flags.append(cls is not None)
    if len(set(flags)) > 1:
        raise NotImplementedError("modular builds a classification head for every target or for none "
                                  f"(got {dict(zip(targets, flags, strict=True))})")
    return bool(flags and flags[0])


def build_modular(seq_len: int, n_features: int, *, preset: str | tuple[str, ...] = (), overrides: dict | None = None,
                  price_targets=None, head_types: dict | None = None) -> ModularModel:
    """Architecture entry: ``preset`` names (presets.py, applied in order), then ``overrides`` (dotted keys), then the
    run's ``price_targets`` / ``head_types`` (what workflow/flat_run.py passes)."""
    settings = settings_preset(*((preset,) if isinstance(preset, str) else tuple(preset)))
    if overrides:
        settings = settings.updated(overrides)
    if price_targets is not None:
        settings = settings.updated({"heads.targets": tuple(price_targets)})
    if head_types is not None:
        settings = settings.updated({"heads.classification": _classification_flag(settings.heads.targets, head_types)})
    return ModularModel(settings, int(seq_len), int(n_features))
