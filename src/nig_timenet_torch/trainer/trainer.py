"""PURPOSE: Trainer: loss weighting (loss_weight, Kendall for the non-excluded task types), train / eval steps and the
    ``fit`` epoch loop; its config is validated by ``trainer.targets`` first and its schedules are parsed once.
TAGS: trainer, fit, compute_losses, kendall uncertainty weighting, scheduled vars, selection metric, resume, config
PITFALLS: ``Trainer.config`` is the dict as given (it is hashed into the RunIdentity); the resolved copies are
    ``targets_cfg`` and ``schedules``. Kendall weights ONLY the task types NOT in
    ``uncertainty_weighting_exclude_task_types`` (default: evidential); the excluded ones are added unweighted.
    A selection metric that is not ``selectable`` (the high/low direction AUCs) raises at construction.

Trainer + compute_losses (source: crypto-signal-prediction trainer/trainer.py @ aeafc564, GenericTrainer
__init__ / _compute_losses / train_step / test_step; BUILD_PLAN.md P18, P22). ``Trainer.fit`` (ROADMAP T1) adds the
epoch loop; its pieces live in schedules.py, tracker.py and checkpoint.py.

L2 kernel regularisation: torch has no per-layer kernel_regularizer, so the model exposes
``regularization_loss()`` (``l2 * sum(w^2)``, no 0.5 factor, NOTES.md #6) and compute_losses adds it once to both
total and raw loss, as the TF trainer adds ``model.losses``.
"""

import contextlib
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.core.seeds import epoch_seed, seed_everything
from nig_timenet_torch.trainer import checkpoint, fit_state
from nig_timenet_torch.trainer.branch_audit import branch_audit
from nig_timenet_torch.trainer.clipping import BranchClipper
from nig_timenet_torch.trainer.cross_section_loss import CROSS_SECTION_LOSSES, cross_section_loss
from nig_timenet_torch.trainer.day_weights import DayWeightSettings, make_day_weighter
from nig_timenet_torch.trainer.direction_balance import direction_balance_loss
from nig_timenet_torch.trainer.groups import BATCH_ORDERS, group_batches, group_chunks, row_groups
from nig_timenet_torch.trainer.identity import RunIdentity
from nig_timenet_torch.trainer.log_groups import GroupedLogs, tensor_logs
from nig_timenet_torch.trainer.loss_balance import make_balancer
from nig_timenet_torch.trainer.mean_shape import mean_shape_logs
from nig_timenet_torch.trainer.objectives import TermContext, objective_loss, resolve_objectives
from nig_timenet_torch.trainer.schedules import (
    LrSettings,
    ParamSchedule,
    PerStepLrSettings,
    apply_schedules,
    lr_at,
    per_step_lr,
)
from nig_timenet_torch.trainer.selection_metric import (
    GROUP_KEY,
    SELECTION_METRICS,
    check_selectable,
    compute_selection_metric,
)
from nig_timenet_torch.trainer.switches import INITS, EmaWeights, apply_init
from nig_timenet_torch.trainer.targets import LOSS_DEFAULTS, resolve_loss, resolve_targets, validate_trainer_config
from nig_timenet_torch.trainer.task_weighting import UncertaintyWeightedLoss
from nig_timenet_torch.trainer.tasks import TASK_REGISTRY
from nig_timenet_torch.trainer.trace import epoch_trace, epoch_trace_mean
from nig_timenet_torch.trainer.tracker import BestTracker, EarlyStopSettings

__all__ = ["Trainer", "compute_losses", "weight_for_target", "FitSettings", "FitResult", "BATCHINGS"]

#: FitSettings.batch_by -> whether ``fit`` needs the group id of every training row (one group = one batch)
BATCHINGS = {"rows": False, "timestamp": True, "day": True}


@dataclass(frozen=True)
class FitSettings:
    """What ``Trainer.fit`` needs besides the data. ``epochs`` has no default (and is not part of the RunIdentity
    hash, so a resumed run may be given more epochs); ``lr=None`` keeps the optimizer's own learning rate."""
    epochs: int
    batch_size: int = 64
    seed: int = 0
    early_stop: EarlyStopSettings = field(default_factory=EarlyStopSettings)
    lr: LrSettings | None = None
    trace: bool = False            # T4: add the trainer trace (trainer/trace.py) to every history row; log-only
    # D-021 switches (TR1); the defaults reproduce the trainer before D-021 and are left out of the run identity
    grad_clip_norm: float | None = None   # clip the global gradient norm per step (TF used 1.0, B-018)
    ema_decay: float | None = None        # evaluate / select / keep an EMA copy of the weights (TF use_ema, B-018)
    init: str = "torch"                   # trainer.switches.INITS, applied at the start of a fresh fit (B-007)
    # Keras ``steps_per_execution``: the logs of this many consecutive steps are read back from the device together
    # (one host sync per group instead of one per step). Speed only: the updates are the same ones, in the same order.
    steps_per_execution: int = 1
    # D-034 (owner 2026-11-17): what one batch is. "rows" = shuffled rows cut into batch_size (as before); a grouping
    # name (BATCHINGS) = every batch holds ALL rows of one group (one timestamp / one UTC day) and the ORDER of the
    # groups is shuffled, not the rows; ``fit`` then needs ``batch_groups`` (the group id of every training row)
    batch_by: str = "rows"
    # experiment arm (flat model, off by default): trainer.groups.BATCH_ORDERS; "time_blocks" batches whole blocks of
    # ``time_block_bars`` consecutive timestamps (the trainer needs ``row_times``); left out of the identity at default
    batch_order: str = "rows"
    time_block_bars: int = 1
    # owner 2026-11-20 (D-039, off by default): day-balanced, failure-weighted loss (trainer.day_weights); ``fit``
    # then needs ``day_groups`` (the UTC day of every training row); left out of the identity at default (None)
    day_weights: DayWeightSettings | None = None
    # owner 2026-11-30 (off by default): a learning rate that changes after EVERY optimizer step
    # (trainer.schedules.PerStepLrSettings; None = the epoch LR / LrSettings decide, exactly as before).
    # ``total_steps=None`` derives it from the batches of one epoch x epochs; set it for a resumable run whose epoch
    # budget may grow, so the trajectory does not move.
    lr_per_step: PerStepLrSettings | None = None

    def __post_init__(self):
        BATCH_ORDERS.entry(self.batch_order)  # unknown names raise now
        if isinstance(self.time_block_bars, bool) or not isinstance(self.time_block_bars, int) \
                or self.time_block_bars < 1:
            raise ValueError(f"time_block_bars must be an integer >= 1, got {self.time_block_bars!r}")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        if isinstance(self.steps_per_execution, bool) or not isinstance(self.steps_per_execution, int) \
                or self.steps_per_execution < 1:
            raise ValueError(f"steps_per_execution must be an integer >= 1, got {self.steps_per_execution!r}")
        if self.grad_clip_norm is not None and not self.grad_clip_norm > 0:
            raise ValueError("grad_clip_norm must be None or > 0")
        if self.ema_decay is not None and not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be None or in (0, 1)")
        INITS.entry(self.init)  # unknown init names raise now
        if self.batch_by not in BATCHINGS:
            raise ValueError(f"batch_by must be one of {sorted(BATCHINGS)}, not {self.batch_by!r}")
        if BATCHINGS[self.batch_by] and BATCH_ORDERS.entry(self.batch_order).meta["needs_times"]:  # order was ignored
            raise ValueError(f"batch_by={self.batch_by!r} (one batch per group) and batch_order="
                             f"{self.batch_order!r} both decide what one batch is: set one of them, the other 'rows'")


@dataclass
class FitResult:
    history: list[dict]            # one dict per finished epoch: epoch, lr, train_*, val_*, selection_metric
    epochs_done: int
    best_epoch: int | None
    best_value: float | None       # the smoothed selection metric at best_epoch
    stopped_early: bool            # early-stop patience ran out (and nothing else)
    restored_best: bool            # the model now holds the weights of best_epoch
    finished: bool                 # every epoch ran or early stopping ended it; False = cut by a deadline or a stop


def weight_for_target(sample_weight, target_name: str, tcfg: dict):
    """sample_weight is one tensor for every target, or a mapping keyed by target name or true_key."""
    if sample_weight is None:
        return None
    if isinstance(sample_weight, Mapping):
        for key in (target_name, tcfg["true_key"]):
            if key in sample_weight:
                return sample_weight[key]
        return None
    return sample_weight


def compute_losses(model: torch.nn.Module, x, y, targets_cfg: dict, scheduled_vars: dict[str, float],
                   loss_weights: dict[str, float], uncertainty_layer: UncertaintyWeightedLoss | None,
                   kendall_task_names: list[str], fixed_task_names: list[str], sample_weight=None,
                   training: bool = False, outputs: dict | None = None, multipliers: dict | None = None):
    """-> (total_loss, raw_loss, per_target_losses, per_stat_values).
    raw_loss = sum of loss * loss_weight (no Kendall terms) + regularisation; total applies Kendall to
    kendall_task_names and adds fixed_task_names unweighted. ``training`` only gates flooding (the model's own
    train()/eval() mode gates dropout). ``outputs``: precomputed model(x) (then x is not used). ``targets_cfg`` must be
    RESOLVED (``targets.resolve_targets``: base and task defaults filled). ``multipliers``: the loss balancer's
    per-target factors (FX2, ``trainer.loss_balance``; None = 1.0), applied with ``loss_weight``."""
    if outputs is None:
        outputs = model(x)
    per_target, per_stat = {}, {}
    for t, tcfg in targets_cfg.items():
        entry = TASK_REGISTRY[tcfg["task_type"]]
        w_t = weight_for_target(sample_weight, t, tcfg)
        if w_t is not None:
            if not entry["supports_sample_weight"]:
                raise ValueError(f"target {t!r} (task type {tcfg['task_type']!r}) does not support sample_weight")
            loss, stats = entry["fn"](y[tcfg["true_key"]], outputs, tcfg, scheduled_vars, sample_weight=w_t)
        else:
            loss, stats = entry["fn"](y[tcfg["true_key"]], outputs, tcfg, scheduled_vars)
        loss = loss.to(torch.float32)
        flood = tcfg["flood_level"]
        if training and flood is not None:
            loss = (loss - float(flood)).abs() + float(flood)
        per_target[t] = loss * (float(loss_weights[t]) * (1.0 if multipliers is None else multipliers[t]))
        for k, v in stats.items():
            per_stat[f"{t}_{k}"] = torch.as_tensor(v, dtype=torch.float32)

    raw = torch.stack(list(per_target.values())).sum()
    if uncertainty_layer is not None:
        total = uncertainty_layer({t: per_target[t] for t in kendall_task_names})
        if fixed_task_names:
            total = total + torch.stack([per_target[t] for t in fixed_task_names]).sum()
    else:
        total = raw
    reg = getattr(model, "regularization_loss", None)
    if reg is not None:
        extra = reg()
        total, raw = total + extra, raw + extra
    return total, raw, per_target, per_stat


class Trainer:
    """GenericTrainer: scheduled_vars (at their schedule ``start`` until ``fit`` sets them per epoch), loss_weights,
    Kendall split, train/eval steps, and (T1) ``fit``: the epoch loop with schedules, early stopping, best weights,
    checkpoint + resume.

    ``tasks_cfg`` is the trainer config dict ({"targets", "loss", optional "constraints"}). ``optimizer`` may be
    None (losses only), a torch Optimizer (the Kendall log-variances are added to it as an extra param group if
    missing), or a callable ``params -> Optimizer``. ``selection_metric`` must be a SELECTION_METRICS name (unknown
    names raise UnknownNameError here, at construction)."""

    def __init__(self, model: torch.nn.Module, tasks_cfg: dict, optimizer=None, selection_metric: str = "val_raw_loss"):
        validate_trainer_config(tasks_cfg)
        check_selectable(selection_metric)
        self.selection_metric = selection_metric
        #: the lr written before each optimizer step of the last training epoch when ``FitSettings.lr_per_step`` is on
        self._per_step_lr: list[float] = []
        #: True = the last input channel is a group (timestamp) id: batches and evaluation chunks hold whole groups
        self.group_channel = False
        #: timestamp id of every TRAIN row (aligned to ``x_train`` of ``fit``); read only by a ``batch_order`` that
        #: needs it (trainer.groups.BATCH_ORDERS "time_blocks"); set by workflow ``build``
        self.row_times = None
        #: the same for the VALIDATION rows (``fit`` hands them to ``evaluate`` as the groups of the cross-section term)
        self.val_times = None
        #: the ``trainer.day_weights.DayWeighter`` of the current ``fit`` (None = unweighted rows)
        self.day_weighter = None
        config = tasks_cfg  # kept as given: it is hashed into the RunIdentity (defaults are never written into it)
        self.model, self.config = model, config
        self.targets_cfg = resolve_targets(config)
        self.target_names = list(self.targets_cfg)
        loss_cfg = resolve_loss(config)
        self.schedules = {n: from_dict(ParamSchedule, c) for n, c in loss_cfg["schedules"].items()}  # parsed once
        self.scheduled_vars = {n: float(s.start) for n, s in self.schedules.items()}
        self.loss_weights = {t: float(c["loss_weight"]) for t, c in self.targets_cfg.items()}
        use_kendall = bool(loss_cfg["use_uncertainty_weighting"])
        excluded = set(loss_cfg["uncertainty_weighting_exclude_task_types"])
        self.kendall_task_names = [t for t, c in self.targets_cfg.items()
                                   if use_kendall and c["task_type"] not in excluded]
        self.fixed_task_names = [t for t in self.target_names if t not in self.kendall_task_names]
        self.uncertainty_layer = (UncertaintyWeightedLoss(self.kendall_task_names, loss_cfg["kendall_init_logvar"])
                                  if self.kendall_task_names else None)
        self.balancer, self._shared = make_balancer(loss_cfg["balance"], self.target_names,
                                                    self.kendall_task_names), None
        if self.balancer.needs_shared:   # FX2: h of the last forward (the model names its shared module)
            dict(model.named_modules())[model.balance_point].register_forward_hook(
                lambda _m, _i, out: setattr(self, "_shared", out))
        first = next(iter(model.parameters()), None)
        if self.uncertainty_layer is not None and first is not None:  # Kendall log-vars live on the model's device
            self.uncertainty_layer.to(first.device)
        #: D-032: the cross-section term ("none" = no term) and its weight; needs ``group_channel``
        self.cross_section, self.cross_section_weight = loss_cfg["cross_section"], float(
            loss_cfg["cross_section_weight"])
        #: DY1: weight of the per-row NIG / class loss while the cross-section term is on (0 = the term alone)
        self.base_loss_weight = float(loss_cfg["base_loss_weight"])
        if self.cross_section not in CROSS_SECTION_LOSSES:
            raise ValueError(f"loss 'cross_section' must be one of {tuple(CROSS_SECTION_LOSSES)}, "
                             f"not {self.cross_section!r}")
        #: D-032: weight of the direction-balance term (0 = no term) and the two-sided targets it reads
        self.direction_balance = float(loss_cfg["direction_balance"])
        self.balance_targets = list(loss_cfg["direction_balance_targets"])
        unknown = sorted(set(self.balance_targets) - set(self.targets_cfg))
        if self.direction_balance < 0 or unknown or (self.direction_balance > 0 and not self.balance_targets):
            raise ValueError(f"loss 'direction_balance' must be >= 0 and name targets of the config "
                             f"('direction_balance_targets'; unknown: {unknown})")
        #: branched training (owner 2026-12-06, trainer.objectives): one loss per branch; None = per-target losses
        self.objectives = None
        #: the branch audit of the last ``fit`` (trainer.branch_audit), None before / without objectives
        self.audit_report = None
        self.ema = None
        if "objectives" in config:
            self._init_objectives(config["objectives"], loss_cfg)
        self.optimizer = self._attach_optimizer(optimizer)

    def _init_objectives(self, cfg: dict, loss_cfg: dict) -> None:
        """Resolve the objectives against the model; the per-target switches that mix losses are refused with them
        (Kendall, a loss balancer, the D-032 terms: a rank term is an objective term instead)."""
        mixed = [k for k, bad in (("use_uncertainty_weighting", bool(loss_cfg["use_uncertainty_weighting"])),
                                  ("balance", loss_cfg["balance"] != LOSS_DEFAULTS["balance"]),
                                  ("cross_section", loss_cfg["cross_section"] != LOSS_DEFAULTS["cross_section"]),
                                  ("direction_balance", float(loss_cfg["direction_balance"]) != 0.0)) if bad]
        if mixed:
            raise ValueError(f"branched training (trainer config 'objectives') refuses the loss switches {mixed}: "
                             "they mix the losses of different branches")
        self.objectives = resolve_objectives(cfg, self.model, self.targets_cfg)

    def _branch_clipper(self) -> BranchClipper:
        """The one-pass per-branch clipper, built once per objectives list."""
        cached = getattr(self, "_clipper", None)
        if cached is None or cached[0] is not self.objectives:
            self._clipper = (self.objectives, BranchClipper(self._branch_params()))
        return self._clipper[1]

    def _branch_params(self) -> list[list[torch.nn.Parameter]]:
        groups = self.model.param_groups()
        return [[p for g in o.branch for p in groups[g]] for o in self.objectives]

    def _branched_losses(self, y, sample_weight, outputs, groups):
        """(total, raw, per-objective losses, stats): the sum of the objectives plus the model's extra losses."""
        if sample_weight is not None and isinstance(sample_weight, Mapping):
            raise NotImplementedError("branched training takes one sample-weight tensor, not a per-target mapping")
        ctx = TermContext(self.targets_cfg, self.scheduled_vars, groups, sample_weight)
        per, stats = {}, {}
        for o in self.objectives:
            loss, st = objective_loss(o, outputs, y, ctx)
            per[o.name] = loss
            stats.update({f"{o.name}_{k}": v for k, v in st.items()})
        total = torch.stack(list(per.values())).sum()
        extra_fn = getattr(self.model, "extra_losses", None)
        extra = list(extra_fn().values()) if extra_fn is not None else []
        if extra:
            total = total + torch.stack([e.to(torch.float32) for e in extra]).sum()
        return total, total, per, stats

    def _audit(self, x, y, batch_size: int) -> dict:
        """The branch audit (trainer.branch_audit) on the first ``batch_size`` training rows (whole timestamps in a
        cross-section run)."""
        dev = self.device
        if self.group_channel:
            ix = group_batches(row_groups(x), batch_size, shuffle=False)[0]
        else:
            ix = torch.arange(min(batch_size, len(x)))
        xb, yb = x[ix].to(dev), {k: v[ix].to(dev) for k, v in y.items()}
        gid = row_groups(xb) if self.group_channel else (None if self.row_times is None else self.row_times[ix].to(dev))
        return branch_audit(self.model, self.objectives, xb, yb, TermContext(self.targets_cfg, self.scheduled_vars,
                                                                             gid))

    def _attach_optimizer(self, optimizer):
        if optimizer is None or isinstance(optimizer, torch.optim.Optimizer):
            if optimizer is not None and self.uncertainty_layer is not None:
                have = {id(p) for g in optimizer.param_groups for p in g["params"]}
                extra = [p for p in self.uncertainty_layer.parameters() if id(p) not in have]
                if extra:
                    optimizer.add_param_group({"params": extra})
            return optimizer
        return optimizer(list(self.parameters()))

    def parameters(self):
        yield from self.model.parameters()
        if self.uncertainty_layer is not None:
            yield from self.uncertainty_layer.parameters()

    def _base_losses(self, x, y, sample_weight, training: bool, outputs: dict | None):
        """The module-level ``compute_losses`` with this trainer's config (the NIG / class losses and Kendall)."""
        return compute_losses(self.model, x, y, self.targets_cfg, self.scheduled_vars, self.loss_weights,
                              self.uncertainty_layer, self.kendall_task_names, self.fixed_task_names,
                              sample_weight=sample_weight, training=training, outputs=outputs,
                              multipliers=self.balancer.multipliers())

    def compute_losses(self, x, y, sample_weight=None, training: bool = False, outputs: dict | None = None,
                       groups: torch.Tensor | None = None, plain: bool = False):
        """``compute_losses`` with this trainer's config; the D-032 terms that are switched on (the cross-section
        term, the direction-balance term) are added to the total and the raw loss and logged as the stats
        ``cross_section_loss`` / ``direction_balance_loss``. ``groups``: the rows' timestamp ids (``evaluate``, or
        a time-block batch); else they are read from the group channel of ``x``.
        ``plain``: the NIG / class losses only, without the D-032 terms
        (the per-head gradient trace, whose rows are not whole timestamps)."""
        if self.objectives is not None:
            outputs = self.model(x) if outputs is None else outputs
            gid = groups if groups is not None else (row_groups(x) if self.group_channel and x is not None else None)
            return self._branched_losses(y, sample_weight, outputs, gid)
        cross = CROSS_SECTION_LOSSES[self.cross_section] is not None
        if plain or (not cross and not self.direction_balance):
            return self._base_losses(x, y, sample_weight, training, outputs)
        if cross and groups is None and not (self.group_channel and x is not None):
            raise ValueError(f"the cross-section loss {self.cross_section!r} needs whole-timestamp batches: run with "
                             f"SplitSettings.cross_section (the group channel) or TrainSettings.batch_order "
                             f"'time_blocks'")
        outputs = self.model(x) if outputs is None else outputs
        total, raw, per_target, stats = self._base_losses(x, y, sample_weight, training, outputs)
        extra = []
        if cross:
            term = cross_section_loss(self.cross_section, outputs, y, self.targets_cfg,
                                      row_groups(x) if groups is None else groups)
            stats["cross_section_loss"] = term.detach().to(torch.float32)
            extra.append(self.cross_section_weight * term)
        if self.direction_balance:
            term = direction_balance_loss(outputs, self.targets_cfg, self.balance_targets)
            stats["direction_balance_loss"] = term.detach().to(torch.float32)
            extra.append(self.direction_balance * term)
        add = torch.stack(extra).sum()
        if cross and self.base_loss_weight != 1.0:
            total, raw = total * self.base_loss_weight, raw * self.base_loss_weight
        return total + add, raw + add, per_target, stats

    @staticmethod
    def _logs(total, raw, per_target, stats) -> dict[str, float]:
        logs = {"total_loss": float(total.detach()), "raw_loss": float(raw.detach())}
        logs.update({f"{t}_loss": float(v.detach()) for t, v in per_target.items()})
        logs.update({k: float(v.detach()) for k, v in stats.items()})
        return logs

    def train_step(self, x, y, sample_weight=None, grad_clip_norm: float | None = None,
                   as_tensors: bool = False, groups: torch.Tensor | None = None) -> dict[str, float]:
        """One optimizer step on (x, y) with the model in train() mode; returns scalar logs. ``grad_clip_norm``
        clips the global norm of every trainer parameter's gradient before the step (None = no clipping).
        ``as_tensors``: the logs stay 0-d device tensors (no host sync; ``_train_epoch`` reads them per group).
        ``groups``: the batch rows' timestamp ids for the cross-section term when ``x`` has no group channel."""
        if self.optimizer is None:
            raise RuntimeError("Trainer has no optimizer")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        begin = getattr(self.model, "begin_competition", None)   # competitive experts: the winner needs the targets
        if begin is not None:
            begin({c["output_keys"]["mu"]: y[c["true_key"]] for c in self.targets_cfg.values()
                   if "mu" in c["output_keys"] and c["true_key"] in y})   # by the mean's output name
        try:
            with self._autocast():
                total, raw, per_target, stats = self.compute_losses(x, y, sample_weight=sample_weight, training=True,
                                                                         groups=groups)
        finally:
            if begin is not None:
                self.model.end_competition()
        self.balancer.update(per_target, self._shared)
        total.backward()
        if grad_clip_norm is not None and self.objectives is not None:   # each branch clipped on its own norm
            self._branch_clipper()(grad_clip_norm)
        elif grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(list(self.parameters()), grad_clip_norm)
        self.optimizer.step()
        if as_tensors:
            return tensor_logs(total, raw, per_target, stats)
        return self._logs(total, raw, per_target, stats)

    @torch.no_grad()
    def eval_step(self, x, y, sample_weight=None) -> dict[str, float]:
        """No-grad eval() pass; scalar logs + ``selection_metric`` (the value of ``self.selection_metric``)."""
        self.model.eval()
        outputs = self.model(x)
        total, raw, per_target, stats = self.compute_losses(x, y, sample_weight=sample_weight, outputs=outputs)
        logs = self._logs(total, raw, per_target, stats)
        logs["selection_metric"] = compute_selection_metric(self.selection_metric, outputs, y, logs)
        return logs

    # ------------------------------------------------------------------------------------------------- fit (T1)
    @torch.no_grad()
    def evaluate(self, x, y, batch_size: int, groups: torch.Tensor | None = None) -> dict[str, float]:
        """eval() pass over ALL rows in batches; losses and the selection metric are computed once on the
        concatenated outputs (an AUC must not be averaged over batches). ``groups`` (no group channel): the rows'
        timestamp ids, for the cross-section term and the rank selection metrics; the model sees plain chunks (its
        rows do not interact), only the loss reads the groups."""
        self.model.eval()
        dev = self.device
        gid = row_groups(x).cpu() if self.group_channel else groups   # chunk borders are found on the CPU
        with self._autocast():
            if self.group_channel:  # whole timestamps per chunk (rows are time-major: workflow cross_section)
                parts = [self.model(x[c].to(dev)) for c in group_chunks(gid, batch_size)]
            else:
                parts = [self.model(xb.to(dev)) for xb in x.split(batch_size)]
        outputs = {k: torch.cat([p[k].float() for p in parts]) for k in parts[0]}
        y = {k: v.to(dev) for k, v in y.items()}
        total, raw, per_target, stats = self.compute_losses(None, y, outputs=outputs,
                                                               groups=None if gid is None else gid.to(dev))
        logs = self._logs(total, raw, per_target, stats)
        labels = y if gid is None else {**y, GROUP_KEY: gid}  # a rank metric reads the timestamps
        logs["selection_metric"] = compute_selection_metric(self.selection_metric, outputs, labels, logs)
        logs.update(mean_shape_logs(outputs, y, self.targets_cfg, gid))     # log-only: lean and calibration slope
        return logs

    #: speed (owner 2026-12-07): the autocast dtype of the forward and the losses (None = full fp32); bf16 on an
    #: Ampere / Ada GPU (L4). The parameters, the optimizer and the gradients stay fp32.
    amp_dtype: torch.dtype | None = None

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    @property
    def device(self) -> torch.device:
        """The model's device: data may stay on the CPU (a big dataset) and is moved batch by batch (B-019)."""
        first = next(iter(self.model.parameters()), None)
        return torch.device("cpu") if first is None else first.device

    def _train_epoch(self, x, y, settings: FitSettings, ema: EmaWeights | None = None, monitor=None,
                     epoch: int = 0, batch_groups: torch.Tensor | None = None) -> dict[str, float]:
        """One shuffled pass; the mean of every log, weighted by batch size; ``ema`` is updated after every step.
        The logs of ``settings.steps_per_execution`` steps are read back together (one host sync per group).
        ``monitor`` (a ``trainer.batch_influence.BatchInfluence``, log-only) is called around every step.
        ``batch_groups``: one batch per group (all its rows), the groups in a shuffled order (``batch_by``).
        With a ``day_weighter`` the rows carry its weights of this epoch (their summary joins the logs)."""
        logs, dev = GroupedLogs(settings.steps_per_execution), self.device
        self._per_step_lr = []
        weights, day_logs = (None, {}) if self.day_weighter is None else self.day_weighter.epoch_weights(
            self, x, y, epoch)
        if batch_groups is not None:
            batches = group_batches(batch_groups, 1)
        elif self.group_channel:
            batches = group_batches(row_groups(x), settings.batch_size)
        else:
            batches = BATCH_ORDERS.entry(settings.batch_order).meta["fn"](
                len(x), settings.batch_size, self.row_times, settings.time_block_bars)
        batches = list(batches)
        steps_this_epoch = len(batches)
        per_step_total = (None if settings.lr_per_step is None
                          else int(settings.lr_per_step.total_steps or steps_this_epoch * settings.epochs))
        for local_step, ix in enumerate(batches):
            if settings.lr_per_step is not None and self.optimizer is not None:
                value = per_step_lr(settings.lr_per_step, epoch * steps_this_epoch + local_step, per_step_total)
                for group in self.optimizer.param_groups:
                    group["lr"] = value
                self._per_step_lr.append(value)
            if monitor is not None:
                monitor.before_step(self, epoch, ix)
            gb = None if self.row_times is None else self.row_times[ix].to(dev)
            step = self.train_step(x[ix].to(dev), {k: v[ix].to(dev) for k, v in y.items()},
                                   sample_weight=None if weights is None else weights[ix].to(dev),
                                   grad_clip_norm=settings.grad_clip_norm, as_tensors=True, groups=gb)
            if monitor is not None:
                monitor.after_step(self, step)
            if ema is not None:
                ema.update(self.model)
            logs.add(len(ix), step)
        return {**logs.means(len(x)), **day_logs}

    def _begin_epoch(self, epoch: int, settings: FitSettings, schedules: dict[str, ParamSchedule]) -> float:
        """Everything that must be a pure function of (settings, epoch) so that resume equals an uninterrupted
        run: lambda schedules, learning rate, and the RNG (dropout masks, shuffle order) reseeded per epoch."""
        apply_schedules(self.scheduled_vars, schedules, epoch)
        if settings.lr is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = lr_at(settings.lr, epoch)
        torch.manual_seed(epoch_seed(settings.seed, epoch))
        return self.optimizer.param_groups[0]["lr"]

    def _state(self, epochs_done: int, tracker: BestTracker, history: list[dict], identity: RunIdentity,
               ema: EmaWeights | None = None) -> dict:
        state = fit_state.base_state(self, epochs_done, tracker, history, identity)
        if ema is not None:  # only with the switch on: a default checkpoint keeps its keys
            state["ema"] = ema.state_dict()
        if self.day_weighter is not None:
            state["day_weights"] = self.day_weighter.state_dict()
        return state

    def _restore(self, ckpt: dict, tracker: BestTracker, identity: RunIdentity, ema: EmaWeights | None = None
                 ) -> list[dict]:
        fit_state.check_checkpoint_identity(ckpt, identity)
        history = fit_state.restore_base(self, ckpt, tracker)
        if ema is not None:
            ema.load_state_dict(ckpt["ema"])
        if self.day_weighter is not None:
            self.day_weighter.load_state_dict(ckpt["day_weights"])
        return history

    def _trace(self, x, y, batch_size: int, batches) -> dict[str, float]:
        """The trace row of the epoch: on the first ``batch_size`` training rows, or the mean over ``batches``."""
        dev = self.device
        if batches is None:
            return epoch_trace(self, x[:batch_size].to(dev), {k: v[:batch_size].to(dev) for k, v in y.items()})
        ix = [torch.as_tensor(b, dtype=torch.long) for b in batches]
        return epoch_trace_mean(self, [(x[i].to(dev), {k: v[i].to(dev) for k, v in y.items()}) for i in ix])

    def _evaluate_with(self, weights: dict | None, x, y, batch_size: int, groups=None) -> dict[str, float]:
        """``evaluate`` with ``weights`` loaded for the pass (the live weights are put back after); None = live."""
        if weights is None:
            return self.evaluate(x, y, batch_size, groups)
        live = fit_state.clone_state(self.model)
        self.model.load_state_dict(weights)
        try:
            return self.evaluate(x, y, batch_size, groups)
        finally:
            self.model.load_state_dict(live)

    def _check_fit(self, settings: FitSettings, run_dir, identity, x_train, batch_groups) -> torch.Tensor | None:
        """Refuse a fit that cannot run as asked (before anything runs); returns the checked ``batch_groups``."""
        fit_state.require_optimizer(self)
        fit_state.check_run_args(run_dir, identity, settings.seed)
        return self._batch_groups(settings, x_train, batch_groups)

    def _batch_groups(self, settings: FitSettings, x_train, batch_groups) -> torch.Tensor | None:
        """The checked group ids of ``batch_by`` (None = row batches): each batch is then ONE whole group (e.g. a
        timestamp or a UTC day), the groups are shuffled and ``batch_size`` is not used."""
        if not BATCHINGS[settings.batch_by]:
            if batch_groups is not None:
                raise ValueError("batch_groups is given but batch_by is 'rows': set batch_by to the grouping")
            return None
        if batch_groups is None:
            raise ValueError(f"batch_by={settings.batch_by!r} needs batch_groups (the group id of every training row)")
        if self.group_channel:
            raise ValueError("batch_by groups rows by date; a cross-section run already batches whole timestamps")
        groups = torch.as_tensor(batch_groups, dtype=torch.int64).reshape(-1)
        if len(groups) != len(x_train):
            raise ValueError(f"batch_groups has {len(groups)} ids for {len(x_train)} training rows")
        return groups

    def fit(self, x_train, y_train, x_val, y_val, settings: FitSettings, *, run_dir=None,
            identity: RunIdentity | None = None, resume: bool = True,
            deadline: float | None = None, on_epoch=None, trace_batches=None, batch_monitor=None,
            batch_groups=None, day_groups=None) -> FitResult:
        """Epoch loop with lambda / LR schedules, early stopping and best weights chosen by ``selection_metric``.

        With ``run_dir`` the state is saved after every epoch (checkpoint.py) and a run folder that already holds a
        checkpoint is RESUMED (``resume=False`` raises instead of overwriting); resume refuses a changed
        ``identity`` (ResumeMismatchError). An ``identity`` whose seed differs from ``settings.seed`` raises
        SeedMismatchError before anything runs (ROADMAP T2). Calling fit again with more ``epochs`` continues the
        run; the result equals an uninterrupted run (bitwise on CPU). At the end the model holds the best weights if
        ``early_stop.restore_best_weights``; the checkpoint keeps the LAST epoch's training state. ``deadline`` (a
        ``time.monotonic()`` value, default None = none) stops the loop before an epoch that would not finish by then
        (judged by the longest epoch of this call; at least one epoch always runs): the per-epoch checkpoint is the
        resume point of the next call. ``trace_batches`` (with ``settings.trace``): index arrays into the training
        rows (``trainer.batch_set.representative_batches``); the trace is then the mean over them instead of the first
        ``batch_size`` rows (log-only either way). D-021 switches: ``settings.init`` re-initialises the model at the
        start of a fresh fit (not on resume); ``grad_clip_norm`` clips every step; with ``ema_decay`` the EMA copy is
        what validation, selection, the best weights and the model at the end hold (the checkpoint keeps both).
        ``batch_monitor``: a log-only ``BatchInfluence`` (trainer/batch_influence.py); ``batch_groups``: the group id
        of every training row, required by (and only by) a grouping ``batch_by`` (``_batch_groups``); ``day_groups``:
        the UTC day of every training row, required by (and only by) ``settings.day_weights``."""
        groups = self._check_fit(settings, run_dir, identity, x_train, batch_groups)
        if self.row_times is None and self.day_weighter is None and batch_monitor is None:   # their ids stay on the CPU
            x_train, y_train, x_val, y_val = _on_device_if_it_fits(self.device, x_train, y_train, x_val, y_val)
        self.day_weighter = make_day_weighter(settings.day_weights, day_groups, len(x_train), grouped_batches=(
            groups is not None or self.group_channel or BATCH_ORDERS.entry(settings.batch_order).meta["needs_times"]))
        seed_everything(settings.seed)
        tracker = BestTracker(settings.early_stop, SELECTION_METRICS.entry(self.selection_metric).meta[
            "higher_is_better"])
        ema, history, best_weights = self._start_or_resume(settings, run_dir, identity, resume, tracker)
        self.ema = ema       # read-only for an on_epoch probe (the EMA copy it should evaluate); None without EMA
        if self.objectives is not None:      # refuse a run whose losses leak out of their branches (owner rule)
            self.audit_report = self._audit(x_train, y_train, settings.batch_size)
            fit_state.save_branch_audit(run_dir, self.audit_report)
        longest = 0.0
        if batch_monitor is not None:
            batch_monitor.start(self)
        for epoch in range(len(history), settings.epochs):
            if tracker.should_stop():
                break
            if deadline is not None and longest and time.monotonic() + longest > deadline:
                break
            t0 = time.monotonic()
            row = self._run_epoch(epoch, x_train, y_train, x_val, y_val, settings, ema, batch_monitor, groups,
                                  trace_batches)
            seconds = time.monotonic() - t0     # one measurement: the deadline estimate and the trace column
            longest = max(longest, seconds)
            if settings.trace:
                row["trace_epoch_seconds"] = seconds
            history.append(row)
            if on_epoch is not None:  # progress display only (e.g. a print); it cannot change training
                on_epoch(dict(row))
            if tracker.update(epoch + 1, row["val_selection_metric"]):
                best_weights = fit_state.clone_state(self.model) if ema is None else ema.weights()
                fit_state.save_best_weights(run_dir, best_weights, tracker, self.selection_metric)
            if run_dir is not None:
                checkpoint.save_checkpoint(run_dir, self._state(epoch + 1, tracker, history, identity, ema))
        restored = fit_state.finish_weights(self.model, best_weights, settings.early_stop.restore_best_weights, ema)
        return FitResult(history, len(history), tracker.best_epoch, tracker.best, tracker.should_stop(), restored,
                         tracker.should_stop() or len(history) >= settings.epochs)

    def _start_or_resume(self, settings: FitSettings, run_dir, identity, resume: bool, tracker: BestTracker):
        """(ema, history, best_weights): from the run folder's checkpoint, or a fresh start (``settings.init``)."""
        ckpt = fit_state.load_resume_checkpoint(run_dir, resume)
        ema = None
        if ckpt is not None:
            ema = None if settings.ema_decay is None else EmaWeights(self.model, settings.ema_decay)
            history = self._restore(ckpt, tracker, identity, ema)
            checkpoint.claim(run_dir)
            return ema, history, None if tracker.best is None else checkpoint.load_best(run_dir)
        checkpoint.claim(run_dir)
        apply_init(settings.init, self.model)       # "torch" (default) changes nothing
        ema = None if settings.ema_decay is None else EmaWeights(self.model, settings.ema_decay)
        return ema, [], None

    def _run_epoch(self, epoch: int, x_train, y_train, x_val, y_val, settings: FitSettings, ema, batch_monitor,
                   groups, trace_batches) -> dict:
        """One epoch: schedules, the training pass, validation (the EMA copy when there is one) and the trace."""
        row = {"epoch": epoch + 1, "lr": self._begin_epoch(epoch, settings, self.schedules)}
        train_logs = self._train_epoch(x_train, y_train, settings, ema, batch_monitor, epoch, groups)
        if settings.lr_per_step is not None and self._per_step_lr:
            row["lr"] = self._per_step_lr[0]
            row["lr_end"] = self._per_step_lr[-1]
        row.update({f"train_{k}": v for k, v in train_logs.items()})
        val = self._evaluate_with(None if ema is None else ema.shadow, x_val, y_val, settings.batch_size,
                                  self.val_times)
        row.update({f"val_{k}": v for k, v in val.items()})
        if settings.trace:
            row.update(self._trace(x_train, y_train, settings.batch_size, trace_batches))
        return row


def _on_device_if_it_fits(dev: torch.device, x_train, y_train: dict, x_val, y_val: dict):
    """Speed only: the fit's train and validation tensors are moved to a CUDA (or TPU) device once when they take less
    than a third of its free memory, so batches are gathered there instead of copied every step (B-019 keeps big data on
    the CPU: that case is unchanged). The caller's tensors are not touched; the values are the same."""
    if dev.type not in ("cuda", "tpu"):
        return x_train, y_train, x_val, y_val
    tensors = [x_train, x_val, *y_train.values(), *y_val.values()]
    need = sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))
    # a TPU (torch_tpu) reports no free memory: a third of its 16 GiB (v5e) is the bound there
    free = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 16 * 2 ** 30
    if need > free / 3:
        return x_train, y_train, x_val, y_val
    move = lambda d: {k: v.to(dev, non_blocking=True) for k, v in d.items()}  # noqa: E731
    return x_train.to(dev), move(y_train), x_val.to(dev), move(y_val)
