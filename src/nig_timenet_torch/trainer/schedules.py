"""PURPOSE: Lambda (loss weight) and learning-rate schedules as pure functions of the epoch number: ``ParamSchedule`` /
    ``schedule_value`` / ``apply_schedules`` and ``LrSettings`` / ``lr_at`` (warm-up, constant, cosine, restarts).
TAGS: schedules, lambda schedule, learning rate, warmup, cosine, warm restarts, epoch, resume, per-step lr
PITFALLS: both functions index the epoch from 0 (``Trainer.fit`` passes the 0-based index; its history rows and
    ``BestTracker.update`` use index + 1); nothing here is saved in a checkpoint, so a schedule must stay a pure
    function of (settings, epoch). An unknown curve / kind raises (TF fell back silently).
    ``PerStepLrSettings`` is opt-in, changes the lr after every optimizer step and is NOT part of the lambda / LR
    epoch schedules; ``FitSettings.lr_per_step=None`` reproduces every run before it existed.

Lambda / learning-rate schedules (ROADMAP T1; source: crypto-signal-prediction trainer/schedules.py, identical at
aeafc564 and cea9cd58). Every function is PURE in the epoch number, which is what makes resume safe: nothing here
is saved in a checkpoint. Unit parity against values computed from the TF source:
tests/trainer/test_schedules_parity.py (reference/data_schedules/schedules.json).

Differences from the TF source, on purpose (rule B5, unknown names raise): an unknown ``schedule`` curve or LR
``kind`` raises ValueError (TF silently used linear / constant); a negative ``warmup_epochs`` raises (TF clamped it
to 0). Defaults of the optional fields equal the ``.get(key, default)`` values of the TF source (see
docs/decisions/D-001-trainer-fit-defaults.md).
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["ParamSchedule", "LrSettings", "PerStepLrSettings", "schedule_value", "apply_schedules",
           "cosine_warm_restarts", "lr_at", "per_step_lr", "PROGRESS_CURVES", "LR_KINDS", "PER_STEP_CURVES"]

#: progress p in [0, 1) -> weight in [0, 1); the curve of a lambda schedule
PROGRESS_CURVES = {
    "linear": lambda p: p,
    "cosine": lambda p: 0.5 * (1 - np.cos(np.pi * p)),
    "exponential": lambda p: p ** 2,
    "sqrt": lambda p: np.sqrt(p),
}


@dataclass(frozen=True)
class ParamSchedule:
    """One entry of ``config["loss"]["schedules"]``: value ``start`` at epoch 0, ``end`` from ``warmup_epochs`` on."""
    start: float
    end: float
    warmup_epochs: int = 0
    schedule: str = "linear"

    def __post_init__(self):
        if self.schedule not in PROGRESS_CURVES:
            raise ValueError(f"unknown schedule {self.schedule!r}; known: {sorted(PROGRESS_CURVES)}")
        if int(self.warmup_epochs) < 0:
            raise ValueError("warmup_epochs must be >= 0")


def schedule_value(p: ParamSchedule, epoch: int) -> float:
    """Value of a scheduled parameter at ``epoch`` (0-based)."""
    warmup = int(p.warmup_epochs)
    if warmup == 0 or epoch >= warmup:
        return p.end
    return float(p.start + (p.end - p.start) * PROGRESS_CURVES[p.schedule](epoch / warmup))


def apply_schedules(scheduled_vars: dict[str, float], schedules: dict[str, ParamSchedule], epoch: int) -> None:
    """Set every scheduled variable to its value at ``epoch`` (in place)."""
    for name, p in schedules.items():
        scheduled_vars[name] = schedule_value(p, epoch)


def cosine_warm_restarts(epoch: int, lr_initial: float, lr_min: float, cycle_length: int = 10,
                         cycle_mult: float = 1.5) -> float:
    cycle_epoch, current_len = epoch, cycle_length
    while cycle_epoch >= current_len:
        cycle_epoch -= current_len
        current_len = int(current_len * cycle_mult)
    progress = cycle_epoch / current_len
    return float(lr_min + 0.5 * (lr_initial - lr_min) * (1 + np.cos(np.pi * progress)))


def _constant(s: "LrSettings", e: int) -> float:
    return s.lr_initial


def _cosine_once(s: "LrSettings", e: int) -> float:
    progress = min(e / max(s.total_epochs, 1), 1.0)
    return float(s.lr_min + 0.5 * (s.lr_initial - s.lr_min) * (1 + np.cos(np.pi * progress)))


def _restarts(s: "LrSettings", e: int) -> float:
    return cosine_warm_restarts(e, s.lr_initial, s.lr_min, s.cycle_length, s.cycle_mult)


#: LR schedule kind -> f(settings, epochs after warm-up)
LR_KINDS = {"constant": _constant, "cosine": _cosine_once, "cosine_restarts": _restarts}


@dataclass(frozen=True)
class LrSettings:
    """Learning-rate schedule: linear warm-up over ``warmup_epochs`` (lr_initial * (epoch + 1) / warmup), then
    ``kind`` counted from the end of the warm-up. ``cycle_*`` only matter for cosine_restarts, ``total_epochs`` for
    cosine (once, then it stays at lr_min)."""
    lr_initial: float
    lr_min: float
    warmup_epochs: int = 0
    kind: str = "constant"
    cycle_length: int = 10
    cycle_mult: float = 1.5
    total_epochs: int = 100

    def __post_init__(self):
        if self.kind not in LR_KINDS:
            raise ValueError(f"unknown lr kind {self.kind!r}; known: {sorted(LR_KINDS)}")
        if not (self.lr_initial > 0 and self.lr_min >= 0 and self.warmup_epochs >= 0):
            raise ValueError("need lr_initial > 0, lr_min >= 0, warmup_epochs >= 0")
        if self.cycle_length < 1 or self.cycle_mult < 1.0:
            raise ValueError("need cycle_length >= 1 and cycle_mult >= 1.0 (else the restart loop never ends)")


def lr_at(s: LrSettings, epoch: int) -> float:
    """Learning rate used during ``epoch`` (0-based)."""
    if s.warmup_epochs and epoch < s.warmup_epochs:
        return s.lr_initial * (epoch + 1) / s.warmup_epochs
    return LR_KINDS[s.kind](s, epoch - s.warmup_epochs)


#: progress p in [0, 1] -> multiplier of (base_lr - floor_lr); the curve of a per-step schedule
PER_STEP_CURVES = {
    "linear": lambda p: 1.0 - p,
    "cosine": lambda p: 0.5 * (1.0 + np.cos(np.pi * p)),
}


@dataclass(frozen=True)
class PerStepLrSettings:
    """A learning rate that changes after EVERY optimizer step (owner task 2026-11-30, idea from the owner's
    ``lr = 0.005 * (1 - it / STEPS) + 0.0002``): ``floor_lr + (base_lr - floor_lr) * curve(step / total_steps)``.

    ``total_steps=None`` lets ``Trainer.fit`` derive it as the batches of one epoch times ``FitSettings.epochs``.
    ``warmup_steps`` ramps linearly from ``base_lr / warmup_steps`` to ``base_lr`` and then runs the curve.
    The value is a pure function of (settings, step), so resume stays exact; the schedule is opt-in (None elsewhere).
    """
    base_lr: float
    floor_lr: float = 0.0
    total_steps: int | None = None
    warmup_steps: int = 0
    curve: str = "linear"

    def __post_init__(self):
        if self.curve not in PER_STEP_CURVES:
            raise ValueError(f"unknown per-step curve {self.curve!r}; known: {sorted(PER_STEP_CURVES)}")
        if not (self.base_lr > 0 and 0 <= self.floor_lr <= self.base_lr):
            raise ValueError("need base_lr > 0 and 0 <= floor_lr <= base_lr")
        if self.total_steps is not None and self.total_steps < 1:
            raise ValueError("total_steps must be None or >= 1")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")


def per_step_lr(s: PerStepLrSettings, step: int, total_steps: int | None = None) -> float:
    """Learning rate to use for optimizer step ``step`` (0-based). ``total_steps`` overrides ``s.total_steps``."""
    total = s.total_steps if total_steps is None else total_steps
    if total is None or int(total) < 1:
        raise ValueError("per-step learning rate needs a positive total_steps (set it on PerStepLrSettings or pass it)")
    total = int(total)
    if s.warmup_steps and step < s.warmup_steps:
        return float(s.base_lr * (step + 1) / s.warmup_steps)
    span = max(total - s.warmup_steps, 1)
    progress = min(max(step - s.warmup_steps, 0) / span, 1.0)
    return float(s.floor_lr + (s.base_lr - s.floor_lr) * PER_STEP_CURVES[s.curve](progress))
