"""PURPOSE:  The trainer seam: ``TRAINERS`` plus the default ``torch`` backend, which composes the existing Trainer
          without changing it, and a ``dry_run`` backend that proves a data/model pipeline without training.
TAGS:     trainer backend, registry, torch trainer, components, dry run, fit settings, per-step lr, contract
PITFALLS: The default backend reuses ``workflow.flat_run.trainer_for_model`` and ``fit_settings_of`` so the trainer
          config and the fit settings are the same objects a normal run builds. It also fits the model's train-fitted
          state (target norm, label scale, input scaler) exactly as ``workflow.run.build`` does before a fit. A
          non-default trainer implements ``fit`` and ``components`` and is registered under a new name; nothing in the
          workflow is edited. ``trainer_options`` rejects unknown keys instead of silently ignoring a typo.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import torch

from nig_timenet_torch.core.registry import Contract, Registry
from nig_timenet_torch.experiment.contracts import (
    DatasetBundle,
    TrainerComponents,
    TrainingResult,
    validate_components,
    validate_training_result,
)
from nig_timenet_torch.trainer.channel_batches import fit_inputs
from nig_timenet_torch.trainer.schedules import PerStepLrSettings

__all__ = ["TRAINERS", "TorchTrainerBackend", "DryRunBackend", "TORCH_OPTION_KEYS"]

TORCH_OPTION_KEYS = ("run_dir", "out", "checkpoint", "epochs", "batch_size", "grad_clip_norm", "ema_decay", "init",
                     "per_sample_lr", "on_epoch")


def _backend_problems(name: str, obj: Any, _meta: Mapping) -> list[str]:
    problems = [f"missing attribute {attr!r}" for attr in ("name", "fit", "components") if not hasattr(obj, attr)]
    problems += [f"{attr!r} is not callable" for attr in ("fit", "components") if hasattr(obj, attr)
                 and not callable(getattr(obj, attr))]
    if hasattr(obj, "name") and obj.name != name:
        problems.append(f"the trainer's name {obj.name!r} differs from its registry name {name!r}")
    return problems


TRAINERS = Registry("trainer", Contract("trainer", required_meta=("description",), validator=_backend_problems))


def _run_of(options: Mapping[str, Any]):
    run = options.get("run")
    if run is None:
        raise ValueError("a trainer backend needs options['run'] (a RunSettings): it carries the split, the trainer "
                         "config, the fit settings and the run folder")
    return run


def _fit_settings(run, options: Mapping[str, Any]):
    """``workflow.flat_run.fit_settings_of`` with the explicit experiment overrides (strict keys)."""
    from nig_timenet_torch.workflow import flat_run

    unknown = sorted(set(options) - {"run"} - set(TORCH_OPTION_KEYS))
    if unknown:
        raise ValueError(f"torch trainer options: unknown key(s) {unknown}; known: {list(TORCH_OPTION_KEYS)}")
    settings = flat_run.fit_settings_of(run)
    changes: dict[str, Any] = {}
    for key in ("epochs", "batch_size", "grad_clip_norm", "ema_decay", "init"):
        if key in options:
            changes[key] = options[key]
    per_step = options.get("per_sample_lr")
    if per_step is not None:
        if isinstance(per_step, Mapping):
            per_step = PerStepLrSettings(**per_step)
        if not isinstance(per_step, PerStepLrSettings):
            raise TypeError("trainer_options.per_sample_lr must be a mapping or PerStepLrSettings")
        changes["lr_per_step"] = per_step
    return dataclasses.replace(settings, **changes) if changes else settings


def _make_trainer(run, model, bundle: DatasetBundle):
    from nig_timenet_torch.workflow import flat_run

    trainer = flat_run.trainer_for_model(run, model, bundle.price_targets)
    trainer.group_channel = bool(run.split.cross_section)
    return trainer


def _fit_trainer_state(trainer, bundle: DatasetBundle, run) -> dict[str, Any]:
    """The train-fitted state a normal ``workflow.run.build`` fits before ``fit``: target norm, label scale, scalers."""
    from nig_timenet_torch.model.label_scale import fit_label_scale
    from nig_timenet_torch.model.scalers import fit_scalers
    from nig_timenet_torch.model.target_norm import fit_target_norm

    extra: dict[str, Any] = {}
    tn_state = fit_target_norm(trainer.model, bundle.train.y)
    if tn_state is not None:
        extra["target_norm"] = tn_state
    fit_label_scale(trainer.model, bundle.train.y)
    x_fit = fit_inputs(bundle.train.x, run.split.cross_section)
    extra["fitted_scalers"] = fit_scalers(trainer.model, x_fit, bundle.train.y)
    return extra


class TorchTrainerBackend:
    """The default backend: the existing ``trainer.trainer.Trainer`` behind the experiment interface."""

    name = "torch"

    def fit(self, model: torch.nn.Module, bundle: DatasetBundle,
            options: Mapping[str, Any]) -> TrainingResult:
        from nig_timenet_torch.colab.identity import identity_for_run
        from nig_timenet_torch.workflow.run_common import code_sha, identity_context

        run = _run_of(options)
        trainer = _make_trainer(run, model, bundle)
        fit_settings = _fit_settings(run, options)
        extra = _fit_trainer_state(trainer, bundle, run)
        manifest = bundle.meta.get("manifest") if isinstance(bundle.meta, Mapping) else None
        checkpointing = bool(options.get("checkpoint", True))
        run_dir = options.get("run_dir", run.run_dir) if checkpointing else None
        identity = (identity_for_run(trainer, fit_settings, run.model, manifest, code_sha(run),
                                     run_context=identity_context(run))
                    if run_dir is not None and manifest is not None else None)
        if run_dir is not None and identity is None:
            raise ValueError("a check-pointed experiment needs the artifact manifest (data provider 'artifact'); an "
                             "in-memory bundle has no data fingerprint, so run with checkpoint=False or no run_dir")
        result = trainer.fit(bundle.train.x, bundle.train.y, bundle.val.x, bundle.val.y, fit_settings,
                             run_dir=run_dir, identity=identity, on_epoch=options.get("on_epoch"))
        extra.update(weights_label="best-epoch" if result.restored_best else "last-epoch", trainer=trainer)
        out = TrainingResult(trainer=self.name, history=result.history, epochs_done=result.epochs_done,
                             best_epoch=result.best_epoch, best_value=result.best_value,
                             finished=result.finished, extra=extra)
        validate_training_result(out, self.name)
        return out

    def components(self, model: torch.nn.Module, bundle: DatasetBundle,
                   options: Mapping[str, Any]) -> TrainerComponents:
        run = _run_of(options)
        trainer = _make_trainer(run, model, bundle)
        components = TrainerComponents(trainer=trainer, objective=trainer.compute_losses, step=trainer.train_step,
                                       evaluate=trainer.evaluate, loop=trainer.fit)
        validate_components(components)
        return components


class DryRunBackend:
    """A backend that trains nothing and reports one zero row. It lets a data provider + model provider be exercised
    from the configuration, and it is the smallest proof that a trainer can be swapped by one setting."""

    name = "dry_run"

    def fit(self, model: torch.nn.Module, bundle: DatasetBundle,
            options: Mapping[str, Any]) -> TrainingResult:
        _run_of(options)
        row = {"epoch": 0, "lr": 0.0, "train_total_loss": 0.0, "val_total_loss": 0.0, "val_selection_metric": 0.0}
        result = TrainingResult(trainer=self.name, history=[row], epochs_done=0, best_epoch=None, best_value=None,
                                finished=True, extra={"dry_run": True, "target_keys": bundle.target_keys})
        validate_training_result(result, self.name)
        return result

    def components(self, model: torch.nn.Module, bundle: DatasetBundle,
                   options: Mapping[str, Any]) -> TrainerComponents:
        _run_of(options)
        noop = lambda *a, **k: None  # noqa: E731 - a deliberate no-op part for a pipeline probe
        components = TrainerComponents(trainer=None, objective=noop, step=noop, evaluate=noop, loop=self.fit)
        validate_components(components)
        return components


TRAINERS.register("torch", TorchTrainerBackend(), version=1,
                  description="the existing Trainer via workflow.flat_run (same config, fit settings and fitted state)")
TRAINERS.register("dry_run", DryRunBackend(), version=1,
                  description="no training; one zero history row (pipeline/probe backend)")
