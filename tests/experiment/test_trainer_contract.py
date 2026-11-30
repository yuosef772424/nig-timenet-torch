"""The trainer contract: the default backend exposes usable parts and the dry-run backend is a real swap."""

from nig_timenet_torch.experiment import TRAINERS, ExperimentSettings, build_experiment_model, run_experiment
from nig_timenet_torch.experiment.contracts import validate_components, validate_training_result
from nig_timenet_torch.experiment.models import MODEL_PROVIDERS
from nig_timenet_torch.experiment.trainers import DryRunTrainer, TorchTrainerBackend
from tests.experiment.contract_checks import check_trainer_backend
from tests.experiment.helpers import make_bundle, make_run


def test_the_torch_backend_exposes_its_parts_and_trains_one_epoch(tmp_path):
    run = make_run(tmp_path)
    bundle = make_bundle()
    model = build_experiment_model(ExperimentSettings(run=run, data_provider="arrays",
                                                      data_options={"bundle": bundle}), bundle)
    backend = TorchTrainerBackend()
    components = backend.components(model, bundle, {"run": run})
    validate_components(components)
    assert components.loop == components.trainer.fit
    result = backend.fit(model, bundle, {"run": run, "checkpoint": False})
    validate_training_result(result, "torch")
    assert result.epochs_done == 1 and result.trainer == "torch"
    assert result.extra["weights_label"] in ("best-epoch", "last-epoch")


def test_the_dry_run_backend_is_registered_and_needs_no_training(tmp_path):
    backend = TRAINERS.get("dry_run")
    assert isinstance(backend, DryRunTrainer)
    bundle = make_bundle()
    result = run_experiment(
        ExperimentSettings(run=make_run(tmp_path), data_provider="arrays", data_options={"bundle": bundle},
                           trainer="dry_run"))
    assert result.training.finished and result.training.epochs_done == 0
    assert result.training.extra["dry_run"] is True


def test_the_reusable_contract_check_passes_the_default_backends(tmp_path):
    run = make_run(tmp_path)
    bundle = make_bundle()
    model = build_experiment_model(
        ExperimentSettings(run=run, data_provider="arrays", data_options={"bundle": bundle}), bundle)
    check_trainer_backend(TRAINERS.get("dry_run"), model, bundle, {"run": run})


def test_the_declared_registry_keeps_the_backend_names():
    assert set(TRAINERS.names()) == {"torch", "dry_run"}
    assert MODEL_PROVIDERS.names()

