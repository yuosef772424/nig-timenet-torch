"""The reusable contract checks of the modular experiment layer.

A new data provider, model provider or trainer backend is tested by building its normal options and calling the
matching ``check_*`` below; each check exercises the whole interface (not just one method) and raises the same
contract error a caller would see. ``tests/experiment/test_template.py`` is the copyable example.
"""

import torch

from nig_timenet_torch.experiment import (
    DatasetBundle,
    TrainerBackend,
    TrainerComponents,
    validate_bundle,
    validate_training_result,
)
from nig_timenet_torch.experiment.contracts import validate_components
from nig_timenet_torch.experiment.models import MODEL_PROVIDERS, validate_model_outputs


def check_data_provider(provider, options: dict) -> DatasetBundle:
    bundle = provider.load(options)
    provider.validate(bundle)
    validate_bundle(bundle)
    assert isinstance(bundle, DatasetBundle)
    return bundle


def check_model_provider(provider, bundle: DatasetBundle, options: dict) -> torch.nn.Module:
    model = provider.build(bundle, options)
    provider.validate(model, bundle)
    validate_model_outputs(model, bundle)
    return model


def check_trainer_backend(backend, model: torch.nn.Module, bundle: DatasetBundle, options: dict) -> None:
    assert isinstance(backend, TrainerBackend)
    components = backend.components(model, bundle, options)
    assert isinstance(components, TrainerComponents)
    validate_components(components)
    result = backend.fit(model, bundle, options)
    validate_training_result(result, backend.name)


def check_default_model_providers(bundle: DatasetBundle, options: dict) -> None:
    """Every registered model provider must pass the same boundary check on the same bundle."""
    for name in MODEL_PROVIDERS.names():
        check_model_provider(MODEL_PROVIDERS.get(name), bundle, options)
