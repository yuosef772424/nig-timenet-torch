"""One setting swaps the data source, the model or the trainer (the acceptance criterion, proved end to end)."""

import pytest

from nig_timenet_torch.core.registry import UnknownNameError
from nig_timenet_torch.experiment import (
    DATA_PROVIDERS,
    TRAINERS,
    ExperimentSettings,
    TrainingResult,
    build_experiment_model,
    run_experiment,
)
from nig_timenet_torch.experiment.contracts import TrainerComponents, validate_components
from nig_timenet_torch.model.architectures import ModelSettings
from tests.experiment.helpers import make_bundle, make_run


class RecordingDataProvider:
    name = "recording_data"

    def __init__(self):
        self.calls = 0

    def load(self, options):
        self.calls += 1
        return make_bundle(seed=7)

    def validate(self, bundle):
        from nig_timenet_torch.experiment import validate_bundle

        validate_bundle(bundle)


class RecordingTrainer:
    name = "recording_trainer"

    def __init__(self):
        self.fits = 0

    def fit(self, model, bundle, options):
        self.fits += 1
        row = {"epoch": 0, "lr": 0.0, "train_total_loss": 0.0, "val_total_loss": 0.0}
        return TrainingResult(trainer=self.name, history=[row], epochs_done=0, best_epoch=None, best_value=None,
                              finished=True, extra={"marks": "recording"})

    def components(self, model, bundle, options):
        noop = lambda *a, **k: None  # noqa: E731
        components = TrainerComponents(trainer=None, objective=noop, step=noop, evaluate=noop, loop=self.fit)
        validate_components(components)
        return components


def _settings(tmp_path, **selection):
    values = dict(run=make_run(tmp_path), data_provider="arrays", data_options={"bundle": make_bundle()},
                  trainer="dry_run", trainer_options={"checkpoint": False})
    values.update(selection)
    return ExperimentSettings(**values)


def test_the_data_source_is_selected_by_a_name(tmp_path):
    provider = RecordingDataProvider()
    DATA_PROVIDERS.register("recording_data", provider, version=1, description="test recorder")
    try:
        result = run_experiment(_settings(tmp_path, data_provider="recording_data", data_options={}))
        assert provider.calls == 1
        assert result.bundle.source == "tests" and result.bundle.train.x.shape[1] == 4
    finally:
        DATA_PROVIDERS.unregister("recording_data")


def test_the_model_is_selected_by_run_model_architecture(tmp_path):
    run = make_run(tmp_path)
    tiny = build_experiment_model(ExperimentSettings(run=run, data_provider="arrays",
                                                     data_options={"bundle": make_bundle()}), make_bundle())
    run2 = run.__class__(run_dir=run.run_dir, data=run.data, split=run.split,
                         model=ModelSettings("nig_timenet_v2", {
                             "d_model": 8, "num_layers": 1, "num_heads": 2, "num_kv_heads": 1, "head_hidden": 8,
                             "class_head_hidden": 4, "dropout": 0.0}), train=run.train)
    other = build_experiment_model(ExperimentSettings(run=run2, data_provider="arrays",
                                                      data_options={"bundle": make_bundle()}), make_bundle())
    assert type(other) is not type(tiny)
    assert type(tiny).__name__ == "TinyMLP"


def test_the_trainer_is_selected_by_a_name(tmp_path):
    backend = RecordingTrainer()
    TRAINERS.register("recording_trainer", backend, version=1, description="test recorder")
    try:
        result = run_experiment(_settings(tmp_path, trainer="recording_trainer", trainer_options={}))
        assert backend.fits == 1 and result.training.trainer == "recording_trainer"
        assert result.training.extra["marks"] == "recording"
    finally:
        TRAINERS.unregister("recording_trainer")


def test_an_unknown_selector_lists_the_known_names(tmp_path):
    with pytest.raises(UnknownNameError, match="Known trainer"):
        run_experiment(_settings(tmp_path, trainer="no_such_trainer"))
    with pytest.raises(UnknownNameError, match="Known data provider"):
        run_experiment(_settings(tmp_path, data_provider="no_such_source"))
