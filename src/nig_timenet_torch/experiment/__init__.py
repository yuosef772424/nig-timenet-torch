"""PURPOSE:  The public door of the modular experiment layer: select a data provider, a model provider and a trainer in
          one ``ExperimentSettings``, then call ``run_experiment``. Importing this package registers the default
          implementations of all three seams.
TAGS:     experiment, modular, data provider, model provider, trainer, registry, config, pipeline, public api
PITFALLS: Importing registers the defaults once per process (the core Registry forbids a second registration of a name).
          A new implementation is registered in its own module and reached by name from the settings; nothing here
          needs to be edited. The package does not change any workflow default.
"""

from nig_timenet_torch.experiment.contracts import (
    DataContractError,
    DataProvider,
    DatasetBundle,
    ModelContractError,
    ModelProvider,
    SplitData,
    TrainerBackend,
    TrainerComponents,
    TrainerContractError,
    TrainingResult,
    validate_bundle,
    validate_training_result,
)
from nig_timenet_torch.experiment.data import DATA_PROVIDERS, ArrayDataProvider, ArtifactDataProvider
from nig_timenet_torch.experiment.models import MODEL_PROVIDERS, ArchitecturesModelProvider
from nig_timenet_torch.experiment.pipeline import ExperimentResult, build_experiment_model, load_bundle, run_experiment
from nig_timenet_torch.experiment.spec import ExperimentSettings
from nig_timenet_torch.experiment.trainers import TRAINERS, DryRunTrainer, TorchTrainerBackend

__all__ = [
    "DATA_PROVIDERS",
    "MODEL_PROVIDERS",
    "TRAINERS",
    "ExperimentSettings",
    "ExperimentResult",
    "DatasetBundle",
    "SplitData",
    "DataProvider",
    "ModelProvider",
    "TrainerBackend",
    "TrainerComponents",
    "TrainingResult",
    "DataContractError",
    "ModelContractError",
    "TrainerContractError",
    "validate_bundle",
    "validate_training_result",
    "run_experiment",
    "load_bundle",
    "build_experiment_model",
    "ArtifactDataProvider",
    "ArrayDataProvider",
    "ArchitecturesModelProvider",
    "TorchTrainerBackend",
    "DryRunTrainer",
]
