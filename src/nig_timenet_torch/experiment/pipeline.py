"""PURPOSE:  The one entry point of a modular experiment: read ``ExperimentSettings``, load and validate the data, build
          the model, run the selected trainer, and return the bundle, the model and the training result.
TAGS:     experiment pipeline, run experiment, data provider, model provider, trainer backend, config driven
PITFALLS: The pipeline never trains by itself and never edits a setting: every choice is a registry name in the
          settings. The data contract and the model boundary are checked before a trainer sees them, so a bad provider
          fails with a readable message instead of a shape error inside the loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from nig_timenet_torch.experiment.contracts import DatasetBundle, TrainingResult, validate_training_result
from nig_timenet_torch.experiment.data import DATA_PROVIDERS
from nig_timenet_torch.experiment.models import MODEL_PROVIDERS
from nig_timenet_torch.experiment.spec import ExperimentSettings
from nig_timenet_torch.experiment.trainers import TRAINERS

__all__ = ["ExperimentResult", "run_experiment", "load_bundle", "build_experiment_model"]


@dataclass(frozen=True)
class ExperimentResult:
    """Everything one experiment produced; ``training.extra['trainer']`` holds the live trainer when there is one."""
    settings: ExperimentSettings
    bundle: DatasetBundle
    model: torch.nn.Module
    training: TrainingResult

    def summary(self) -> dict[str, Any]:
        """A small JSON-friendly description (selectors, data shape, epochs) for a log or a notebook."""
        return {"data_provider": self.settings.data_provider, "model_provider": self.settings.model_provider,
                "model_architecture": self.settings.run.model.architecture,
                "trainer": self.training.trainer, "rows": {"train": len(self.bundle.train),
                                                           "val": len(self.bundle.val)},
                "seq_len": self.bundle.seq_len, "n_features": self.bundle.n_features,
                "price_targets": list(self.bundle.price_targets), "epochs_done": self.training.epochs_done,
                "best_epoch": self.training.best_epoch, "finished": self.training.finished}


def load_bundle(settings: ExperimentSettings) -> DatasetBundle:
    """Load and validate the bundle of ``settings.data_provider`` (the data seam in one call)."""
    provider = DATA_PROVIDERS.get(settings.data_provider)
    options: dict[str, Any] = {"run": settings.run, **settings.data_options}
    bundle = provider.load(options)
    provider.validate(bundle)
    return bundle


def build_experiment_model(settings: ExperimentSettings, bundle: DatasetBundle) -> torch.nn.Module:
    """Build and validate the model of ``settings.model_provider`` (``run.model`` is the selector)."""
    provider = MODEL_PROVIDERS.get(settings.model_provider)
    options: dict[str, Any] = {"run": settings.run, **settings.model_options}
    model = provider.build(bundle, options)
    provider.validate(model, bundle)
    return model


def run_experiment(settings: ExperimentSettings, out=None) -> ExperimentResult:
    """data -> validate -> model -> validate -> trainer -> fit. ``out`` is handed to the trainer (a report folder for a
    backend that writes one; the default torch backend keeps checkpoints in ``run.run_dir``)."""
    if not isinstance(settings, ExperimentSettings):
        raise TypeError(f"run_experiment needs ExperimentSettings, got {type(settings).__name__}")
    bundle = load_bundle(settings)
    model = build_experiment_model(settings, bundle)
    backend = TRAINERS.get(settings.trainer)
    options: dict[str, Any] = {"run": settings.run, "out": out, **settings.trainer_options}
    result = backend.fit(model, bundle, options)
    validate_training_result(result, settings.trainer)
    return ExperimentResult(settings=settings, bundle=bundle, model=model, training=result)
