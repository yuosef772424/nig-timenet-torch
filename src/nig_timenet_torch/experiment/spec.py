"""PURPOSE:  The one configuration of a modular experiment: the existing ``RunSettings`` plus the three selector names
          (data provider, model provider, trainer) and their private options. ``from_dict`` is strict, so an unknown
          selector or option is named before anything runs.
TAGS:     experiment settings, config, data provider, model provider, trainer, strict settings, from dict, one cell
PITFALLS: The selectors are NOT added to ``RunSettings`` / ``TrainSettings`` / ``LoaderSettings``: those classes are
          hashed into the RunIdentity and pinned by tests. This wrapper is the only place a swap is configured.
          ``run.model.architecture`` remains the model selector (there is no second model setting here).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from nig_timenet_torch.core.config import from_dict as build
from nig_timenet_torch.core.config import to_dict
from nig_timenet_torch.core.registry import unknown_names_text
from nig_timenet_torch.workflow.settings import RunSettings

__all__ = ["ExperimentSettings", "EXPERIMENT_KEYS"]

#: every top-level key ``ExperimentSettings.from_dict`` accepts
EXPERIMENT_KEYS = ("run", "data_provider", "data_options", "model_provider", "model_options", "trainer",
                   "trainer_options")


@dataclass(frozen=True)
class ExperimentSettings:
    """One experiment = the run settings (data path, split, model, train, evaluation) + which implementation of each
    seam to use. Change a provider/backend by changing one string; its options live beside it.

    ``data_options`` is passed to the data provider; the artifact provider ignores it (the path and split are in
    ``run``). ``trainer_options`` accepts the flat ``FitSettings`` overrides listed by the backend, plus
    ``per_sample_lr`` (see ``trainer.schedules.PerStepLrSettings``). ``model_options`` is reserved for a model provider
    that needs more than ``run.model``; the default provider uses ``run.model`` only.
    """
    run: RunSettings
    data_provider: str = "artifact"
    data_options: Mapping[str, Any] = field(default_factory=dict)
    model_provider: str = "architectures"
    model_options: Mapping[str, Any] = field(default_factory=dict)
    trainer: str = "torch"
    trainer_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("data_provider", "model_provider", "trainer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"ExperimentSettings.{name} must be a non-empty string, got {value!r}")
        for name in ("data_options", "model_options", "trainer_options"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"ExperimentSettings.{name} must be a mapping, got {type(value).__name__}")
            object.__setattr__(self, name, dict(value))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ExperimentSettings":
        """Build from the notebook's config dict. Unknown keys raise with the known list and a did-you-mean; ``run`` is
        built by ``core.config.from_dict`` so its own unknown keys raise in the same way."""
        if not isinstance(d, Mapping):
            raise TypeError(f"ExperimentSettings.from_dict needs a mapping, got {type(d).__name__}")
        unknown = [k for k in d if k not in EXPERIMENT_KEYS]
        if unknown:
            raise ValueError(f"ExperimentSettings: unknown key(s) {unknown_names_text(unknown, EXPERIMENT_KEYS)}. "
                             f"Known keys: {list(EXPERIMENT_KEYS)}")
        if "run" not in d:
            raise ValueError("ExperimentSettings: missing required key 'run' (a RunSettings mapping with run_dir, "
                             "data, split, model and train)")
        run = d["run"]
        if isinstance(run, RunSettings):
            run_obj = run
        elif isinstance(run, Mapping):
            run_obj = build(RunSettings, run)
        else:
            raise TypeError(f"ExperimentSettings.run must be a RunSettings or a mapping, got {type(run).__name__}")
        return cls(run=run_obj,
                   data_provider=d.get("data_provider", "artifact"),
                   data_options=d.get("data_options", {}),
                   model_provider=d.get("model_provider", "architectures"),
                   model_options=d.get("model_options", {}),
                   trainer=d.get("trainer", "torch"),
                   trainer_options=d.get("trainer_options", {}))

    def to_dict(self) -> dict[str, Any]:
        return {"run": to_dict(self.run), "data_provider": self.data_provider,
                "data_options": to_dict(self.data_options), "model_provider": self.model_provider,
                "model_options": to_dict(self.model_options), "trainer": self.trainer,
                "trainer_options": to_dict(self.trainer_options)}
