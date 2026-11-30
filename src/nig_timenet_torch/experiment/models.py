"""PURPOSE:  The model-provider seam: ``MODEL_PROVIDERS`` and the default ``architectures`` provider, which builds from
          the existing ``ARCHITECTURES`` registry and checks the output boundary of the built module.
TAGS:     model provider, registry, architectures, model contract, output keys, build model, plugin
PITFALLS: The architecture is chosen by ``run.model.architecture`` (one source of truth). A model provider must not
          train and must not read the test split. The output check requires the head keys of every price target; the
          model may emit extra keys (auxiliary heads). ``n_features`` follows ``workflow.flat_run.make_trainer``: the
          timestamp channel of a cross-section run is not a model input.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from nig_timenet_torch.core.registry import Contract, Registry
from nig_timenet_torch.experiment.contracts import DatasetBundle, ModelContractError
from nig_timenet_torch.model.heads import head_spec

__all__ = ["MODEL_PROVIDERS", "ArchitecturesModelProvider", "required_output_keys", "validate_model_outputs"]

MODEL_PROVIDERS = Registry("model provider", Contract("model provider", required_meta=("description",)))


def _provider_problems(name: str, obj: Any, _meta: Mapping) -> list[str]:
    problems = [f"missing attribute {attr!r}" for attr in ("name", "build", "validate") if not hasattr(obj, attr)]
    problems += [f"{attr!r} is not callable" for attr in ("build", "validate") if hasattr(obj, attr)
                 and not callable(getattr(obj, attr))]
    if hasattr(obj, "name") and obj.name != name:
        problems.append(f"the model provider's name {obj.name!r} differs from its registry name {name!r}")
    return problems


MODEL_PROVIDERS = Registry("model provider", Contract("model provider", required_meta=("description",),
                                                      validator=_provider_problems))


def required_output_keys(price_targets, head_kinds: tuple[str, ...] = ("nig_regression", "binary_classification")
                         ) -> set[str]:
    """Every output key the default head kinds claim for ``price_targets`` (the model boundary, not a layer name)."""
    keys: set[str] = set()
    for target in price_targets:
        for kind in head_kinds:
            spec = head_spec(kind, target)
            keys.update(spec.output_keys.values())
            keys.update(spec.extra_output_keys.values())
    return keys


def validate_model_outputs(model: torch.nn.Module, bundle: DatasetBundle,
                           head_kinds: tuple[str, ...] = ("nig_regression", "binary_classification")) -> None:
    """One eval-mode forward on zeros; raise ``ModelContractError`` listing every missing / malformed output key."""
    first = next(iter(model.parameters()), None)
    device = torch.device("cpu") if first is None else first.device
    cross = 0
    run = bundle.meta.get("run") if isinstance(bundle.meta, Mapping) else None
    if run is not None:
        cross = int(getattr(run.settings.split, "cross_section", False))
    n_features = bundle.n_features - cross
    if n_features < 1:
        raise ModelContractError(f"the model expects {n_features} input features after removing the cross-section "
                                 f"timestamp channel; the bundle has {bundle.n_features}")
    x = torch.zeros(1, bundle.seq_len, n_features, dtype=torch.float32, device=device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(x)
    finally:
        model.train(was_training)
    if not isinstance(out, dict):
        raise ModelContractError(f"model forward must return a dict of named outputs, got {type(out).__name__}")
    required = required_output_keys(bundle.price_targets, head_kinds)
    problems = []
    missing = sorted(required - set(out))
    if missing:
        problems.append(f"missing output key(s): {missing}")
    for key in sorted(required & set(out)):
        value = out[key]
        if not isinstance(value, torch.Tensor):
            problems.append(f"output {key!r} is {type(value).__name__}, not a torch.Tensor")
        elif value.shape[0] != 1:
            problems.append(f"output {key!r} has batch {value.shape[0]}, expected 1 for a one-row probe")
        elif value.numel() and not bool(torch.isfinite(value).all()):
            problems.append(f"output {key!r} contains NaN or inf on zeros")
    if problems:
        raise ModelContractError("model violates the boundary contract (forward(x) -> dict of HEAD_REGISTRY output "
                                 "keys, batch first):\n  - " + "\n  - ".join(problems))


class ArchitecturesModelProvider:
    """The default provider: ``run.model`` -> ``flat_run.model_settings`` -> ``model.architectures.build_model``."""

    name = "architectures"

    def build(self, bundle: DatasetBundle, options: Mapping[str, Any]) -> torch.nn.Module:
        from nig_timenet_torch.core.seeds import seed_everything
        from nig_timenet_torch.model.architectures import ModelSettings, build_model
        from nig_timenet_torch.workflow import flat_run
        from nig_timenet_torch.workflow.run_common import pick_device

        run = options.get("run")
        base = run.model if run is not None else ModelSettings()
        settings = flat_run.model_settings(base, bundle.price_targets)
        if run is not None:
            seed_everything(run.train.seed)  # model init only; Trainer.fit seeds the training loop again
        cross = int(run.split.cross_section) if run is not None else 0
        model = build_model(settings, bundle.seq_len, bundle.n_features - cross)
        device = pick_device(run) if run is not None else torch.device("cpu")
        return model.to(device)

    def validate(self, model: torch.nn.Module, bundle: DatasetBundle) -> None:
        validate_model_outputs(model, bundle)


MODEL_PROVIDERS.register("architectures", ArchitecturesModelProvider(), version=1,
                         description="run.model.architecture -> ARCHITECTURES.build_model + boundary output check")
