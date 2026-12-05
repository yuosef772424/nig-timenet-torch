"""PURPOSE:  The contracts of one modular experiment: the dataset bundle a data provider returns, the model and trainer
          protocols a new implementation follows, and the one validator that turns every contract violation into a
          readable message.
TAGS:     experiment, contract, data provider, model provider, trainer backend, dataset bundle, validation, plugins
PITFALLS: The bundle is the boundary, not the source: a new data source only has to produce these tensors and keys.
          Targets and feature names are metadata; never infer a label key from a column position. The validator lists
          every problem at once and explains what was expected (a one-line "invalid data" is not a contract).
          A trainer backend must expose its independent pieces through ``components`` so one piece can be used alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

__all__ = [
    "ExperimentContractError",
    "DataContractError",
    "ModelContractError",
    "TrainerContractError",
    "SplitData",
    "DatasetBundle",
    "DataProvider",
    "ModelProvider",
    "TrainerComponents",
    "TrainingResult",
    "TrainerBackend",
    "validate_bundle",
    "validate_components",
    "validate_training_result",
]


class ExperimentContractError(ValueError):
    """Base class of a contract violation in the modular experiment layer."""


class DataContractError(ExperimentContractError):
    """A data provider returned a bundle that does not honour the dataset contract."""


class ModelContractError(ExperimentContractError):
    """A model provider returned a module that does not honour the output contract."""


class TrainerContractError(ExperimentContractError):
    """A trainer backend does not honour the trainer protocol."""


@dataclass(frozen=True)
class SplitData:
    """One split as the trainer consumes it: ``x`` is ``(rows, seq_len, features)`` float32 on the CPU, ``y`` maps a
    label key to a ``(rows,)`` float32 vector."""
    x: torch.Tensor
    y: Mapping[str, torch.Tensor]
    rows: np.ndarray | None = field(default=None, compare=False, repr=False)

    def __len__(self) -> int:
        return int(self.x.shape[0]) if isinstance(self.x, torch.Tensor) and self.x.ndim >= 1 else 0


@dataclass(frozen=True)
class DatasetBundle:
    """The input boundary of an experiment: what any data provider returns and the trainer reads.

    ``feature_names`` names the input channels in order; ``extra_channels`` counts channels appended by the workflow
    (timestamp / coin id of a cross-section run) that have no feature name. ``normalization`` is a human-readable label
    of the transformation already applied (the bundle holds normalised inputs, exactly as the artifact does).
    ``meta`` is provider-private (the artifact provider keeps the loaded ``Run``, manifest, row indices and dataset
    there); nothing in the experiment layer reads it except the default backend, which needs it for a run identity.
    """
    train: SplitData
    val: SplitData
    price_targets: tuple[str, ...]
    feature_names: tuple[str, ...]
    timeframes: tuple[str, ...]
    base_tf: str
    normalization: str
    source: str
    test: SplitData | None = None
    extra_channels: int = 0
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def seq_len(self) -> int:
        return int(self.train.x.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.train.x.shape[2])

    @property
    def target_keys(self) -> tuple[str, ...]:
        return tuple(self.train.y)


@runtime_checkable
class DataProvider(Protocol):
    """A named source of ``DatasetBundle``. ``load`` raises with the provider's own message; ``validate`` raises
    ``DataContractError`` (or delegates to ``validate_bundle``)."""
    name: str

    def load(self, options: Mapping[str, Any]) -> DatasetBundle: ...

    def validate(self, bundle: DatasetBundle) -> None: ...


@runtime_checkable
class ModelProvider(Protocol):
    """A named model builder. It must not train and must not read the test split."""
    name: str

    def build(self, bundle: DatasetBundle, options: Mapping[str, Any]) -> torch.nn.Module: ...

    def validate(self, model: torch.nn.Module, bundle: DatasetBundle) -> None: ...


@dataclass(frozen=True)
class TrainerComponents:
    """The independent pieces of a trainer backend. ``loop`` is the whole fit; the other three can be used alone
    (objective without an optimiser, one step without a loop, evaluation without training)."""
    trainer: Any
    objective: Callable[..., Any]
    step: Callable[..., Any]
    evaluate: Callable[..., Any]
    loop: Callable[..., Any]


@dataclass
class TrainingResult:
    """What a trainer backend reports; the fields mirror ``trainer.trainer.FitResult`` without binding the experiment
    layer to that class."""
    trainer: str
    history: list[dict]
    epochs_done: int
    best_epoch: int | None
    best_value: float | None
    finished: bool
    extra: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class TrainerBackend(Protocol):
    """A named trainer. ``fit`` is the whole run; ``components`` exposes the parts for partial use."""
    name: str

    def fit(self, model: torch.nn.Module, bundle: DatasetBundle,
            options: Mapping[str, Any]) -> TrainingResult: ...

    def components(self, model: torch.nn.Module, bundle: DatasetBundle,
                   options: Mapping[str, Any]) -> TrainerComponents: ...


def _is_tensor(name: str, value, problems: list[str]) -> bool:
    if not isinstance(value, torch.Tensor):
        problems.append(f"{name} must be a torch.Tensor, got {type(value).__name__}")
        return False
    return True


def _finite_sample(x: torch.Tensor, limit: int = 2_000_000) -> bool:
    """Finite check without allocating a mask for a very large array (the first/last rows are sampled then)."""
    if x.numel() <= limit:
        return bool(torch.isfinite(x).all())
    keep = max(1, limit // max(1, int(x[0].numel())))
    return bool(torch.isfinite(x[:keep]).all() and torch.isfinite(x[-keep:]).all())


def _check_split(name: str, split, problems: list[str]) -> tuple[int, int] | None:
    if not isinstance(split, SplitData):
        problems.append(f"{name} must be a SplitData, got {type(split).__name__}")
        return None
    if not _is_tensor(f"{name}.x", split.x, problems):
        return None
    x = split.x
    if x.ndim != 3:
        problems.append(f"{name}.x must have shape (rows, seq_len, features), got {tuple(x.shape)}")
        return None
    if x.dtype != torch.float32:
        problems.append(f"{name}.x must be float32 (the model's input dtype), got {x.dtype}")
    if x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        problems.append(f"{name}.x must have rows, seq_len and features >= 1, got {tuple(x.shape)}")
    if x.numel() and not _finite_sample(x):
        problems.append(f"{name}.x contains NaN or inf")
    if not isinstance(split.y, Mapping) or not split.y:
        problems.append(f"{name}.y must be a non-empty mapping of label key -> (rows,) tensor")
        return (int(x.shape[1]), int(x.shape[2]))
    for key, value in split.y.items():
        if not isinstance(key, str) or not key:
            problems.append(f"{name}.y has a non-string or empty label key: {key!r}")
            continue
        if not _is_tensor(f"{name}.y[{key!r}]", value, problems):
            continue
        if value.ndim != 1:
            problems.append(f"{name}.y[{key!r}] must be 1-D (rows,), got {tuple(value.shape)}")
        if value.dtype != torch.float32:
            problems.append(f"{name}.y[{key!r}] must be float32, got {value.dtype}")
        if value.shape[0] != x.shape[0]:
            problems.append(f"{name}.y[{key!r}] has {value.shape[0]} rows, {name}.x has {x.shape[0]}")
        if value.numel() and not _finite_sample(value):
            problems.append(f"{name}.y[{key!r}] contains NaN or inf")
    return (int(x.shape[1]), int(x.shape[2]))


def validate_bundle(bundle: DatasetBundle) -> None:
    """Raise ``DataContractError`` listing EVERY problem of ``bundle`` (shape, dtype, finiteness, label rows, target
    names, channel names, timeframe facts). The message starts with what a provider must return."""
    if not isinstance(bundle, DatasetBundle):
        raise DataContractError(f"a data provider must return a DatasetBundle, got {type(bundle).__name__}")
    problems: list[str] = []
    train_shape = _check_split("train", bundle.train, problems)
    val_shape = _check_split("val", bundle.val, problems)
    if bundle.test is not None:
        test_shape = _check_split("test", bundle.test, problems)
        if test_shape is not None and train_shape is not None and test_shape != train_shape:
            problems.append(f"test has (seq_len, features) {test_shape}, train has {train_shape}")
    if train_shape is not None and val_shape is not None and train_shape != val_shape:
        problems.append(f"val has (seq_len, features) {val_shape}, train has {train_shape}")
    if train_shape is not None:
        seq_len, n_features = train_shape
        names = tuple(bundle.feature_names)
        if len(names) + int(bundle.extra_channels) != n_features:
            problems.append(
                f"feature_names has {len(names)} names + extra_channels {bundle.extra_channels} != n_features "
                f"{n_features} (name every input channel, or count the appended timestamp/coin channels in "
                f"extra_channels)")
        if any(not isinstance(n, str) or not n for n in names):
            problems.append("feature_names must be non-empty strings")
        if not isinstance(bundle.extra_channels, int) or bundle.extra_channels < 0:
            problems.append(f"extra_channels must be an integer >= 0, got {bundle.extra_channels!r}")
    targets = tuple(bundle.price_targets)
    if not targets or any(not isinstance(t, str) or not t for t in targets):
        problems.append("price_targets must be a non-empty tuple of target names")
    if len(set(targets)) != len(targets):
        problems.append(f"price_targets repeats a target: {targets}")
    if not isinstance(bundle.timeframes, tuple):
        problems.append("timeframes must be a tuple (it may be empty for a source without a timeframe)")
    if not isinstance(bundle.base_tf, str) or not bundle.base_tf:
        problems.append("base_tf must be a non-empty string")
    if not isinstance(bundle.normalization, str) or not bundle.normalization:
        problems.append(
            "normalization must name the input transformation already applied (e.g. 'artifact/robust/window_scale')")
    if not isinstance(bundle.source, str) or not bundle.source:
        problems.append("source must name where the data came from")
    if problems:
        raise DataContractError(
            "dataset bundle violates the data contract (a provider must return x (rows, seq_len, features) float32, "
            "y {label_key: (rows,) float32}, price_targets, feature_names + extra_channels, timeframes, base_tf, "
            "normalization and source):\n  - " + "\n  - ".join(problems))


def validate_components(components: TrainerComponents) -> None:
    """Raise ``TrainerContractError`` unless every independent piece is callable (a backend may leave ``trainer``
    empty, but it must expose objective/step/evaluate/loop)."""
    if not isinstance(components, TrainerComponents):
        raise TrainerContractError(f"components() must return TrainerComponents, got {type(components).__name__}")
    missing = [n for n in ("objective", "step", "evaluate", "loop") if not callable(getattr(components, n))]
    if missing:
        raise TrainerContractError(f"TrainerComponents is missing callable(s): {missing}")


def validate_training_result(result: TrainingResult, name: str = "trainer") -> None:
    """Raise ``TrainerContractError`` for a result a caller cannot read."""
    if not isinstance(result, TrainingResult):
        raise TrainerContractError(f"{name}: fit() must return TrainingResult, got {type(result).__name__}")
    if not isinstance(result.history, list) or any(not isinstance(row, dict) for row in result.history):
        raise TrainerContractError(f"{name}: history must be a list of dict rows")
    if result.epochs_done < 0:
        raise TrainerContractError(f"{name}: epochs_done must be >= 0")
    if result.best_epoch is not None and not isinstance(result.best_epoch, int):
        raise TrainerContractError(f"{name}: best_epoch must be an int or None")
    if result.best_value is not None and not isinstance(result.best_value, (int, float)):
        raise TrainerContractError(f"{name}: best_value must be a number or None")
    if not isinstance(result.finished, bool):
        raise TrainerContractError(f"{name}: finished must be a bool")
