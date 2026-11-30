"""PURPOSE:  The data-provider seam: ``DATA_PROVIDERS`` plus the artifact provider (the existing loader and split, so
          current behaviour is unchanged) and an in-memory array provider for tests and small experiments.
TAGS:     data provider, registry, artifact provider, array provider, dataset bundle, loader, split, contract
PITFALLS: ``ArtifactDataProvider`` calls ``workflow.run.prepare`` and therefore uses the artifact loader, the purge /
          embargo split, the target retargeting and ``flat_inputs`` exactly as a normal run does. It does not train.
          The test split is not materialised unless ``include_test=True`` (it is optional in the contract).
          A new source is one class with ``name``, ``load`` and ``validate``, then one ``DATA_PROVIDERS.register`` line.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nig_timenet_torch.core.registry import Contract, Registry
from nig_timenet_torch.experiment.contracts import DatasetBundle, SplitData, validate_bundle

__all__ = ["DATA_PROVIDERS", "ArtifactDataProvider", "ArrayDataProvider", "bundle_from_run"]

def _provider_problems(_name: str, obj: Any, _meta: Mapping) -> list[str]:
    problems = [f"missing attribute {attr!r}" for attr in ("name", "load", "validate") if not hasattr(obj, attr)]
    problems += [f"{attr!r} is not callable" for attr in ("load", "validate") if hasattr(obj, attr)
                 and not callable(getattr(obj, attr))]
    if hasattr(obj, "name") and obj.name != _name:
        problems.append(f"the provider's name {obj.name!r} differs from its registry name {_name!r}")
    return problems


DATA_PROVIDERS = Registry("data provider", Contract("data provider", required_meta=("description",),
                                                   validator=_provider_problems))


def _run_of(options: Mapping[str, Any]):
    run = options.get("run")
    if run is None:
        raise ValueError("the artifact data provider needs options['run'] (a RunSettings); it reads the data path, "
                         "the split, the model and the training settings from it")
    return run


def bundle_from_run(run, *, source: str | None = None, include_test: bool = False) -> DatasetBundle:
    """The ``DatasetBundle`` of an already prepared ``workflow.run.Run`` (train / val inputs are the run's own)."""
    ds = run.dataset
    x_train, y_train = run.x["train"], run.y["train"]
    x_val, y_val = run.x["val"], run.y["val"]
    n_features = int(x_train.shape[2])
    names = tuple(str(n) for n in ds.get("feature_order", ()))
    if len(names) > n_features:
        names = ()
    test = None
    if include_test:
        from nig_timenet_torch.workflow import flat_run
        from nig_timenet_torch.workflow.settings import RunSettings

        settings: RunSettings = run.settings
        x_test, y_test = flat_run.flat_inputs(ds, run.idx["test"], settings.split.cross_section,
                                              settings.split.coin_channel, settings.data.input_timeframes)
        test = SplitData(x_test, y_test, rows=run.idx["test"])
    return DatasetBundle(
        train=SplitData(x_train, y_train, rows=run.idx["train"]),
        val=SplitData(x_val, y_val, rows=run.idx["val"]),
        test=test,
        price_targets=tuple(run.targets),
        feature_names=names,
        extra_channels=n_features - len(names),
        timeframes=tuple(ds.get("timeframes", ())),
        base_tf=str(ds.get("base_tf", "")),
        normalization=f"artifact:{ds.get('scaler_type', 'unknown')}/{ds.get('price_norm_mode', 'unknown')}",
        source=source or f"artifact:{run.art.path}",
        meta={"run": run, "manifest": run.art.manifest, "dataset": ds, "idx": run.idx, "bounds": run.bounds},
    )


class ArtifactDataProvider:
    """The default provider: the existing contract artifact -> split -> inputs path (``workflow.run.prepare``)."""

    name = "artifact"

    def load(self, options: Mapping[str, Any]) -> DatasetBundle:
        run = _run_of(options)
        from nig_timenet_torch.workflow.run import prepare

        prepared = prepare(run)
        return bundle_from_run(prepared, source=f"artifact:{prepared.art.path}",
                               include_test=bool(options.get("include_test", False)))

    def validate(self, bundle: DatasetBundle) -> None:
        validate_bundle(bundle)


class ArrayDataProvider:
    """An in-memory bundle under ``options['bundle']``: tests, the notebook's own toy data, and a model/trainer try
    without a prepared artifact. It still goes through the same ``validate_bundle``."""

    name = "arrays"

    def load(self, options: Mapping[str, Any]) -> DatasetBundle:
        bundle = options.get("bundle")
        if not isinstance(bundle, DatasetBundle):
            raise ValueError("the arrays data provider needs options['bundle'] = DatasetBundle(...); build one with "
                             "SplitData(x, y) for train and val")
        validate_bundle(bundle)
        return bundle

    def validate(self, bundle: DatasetBundle) -> None:
        validate_bundle(bundle)


DATA_PROVIDERS.register("artifact", ArtifactDataProvider(), version=1,
                        description="contract artifact -> workflow.run.prepare (loader, split, retarget, inputs)")
DATA_PROVIDERS.register("arrays", ArrayDataProvider(), version=1,
                        description="an in-memory DatasetBundle passed as options['bundle']")
