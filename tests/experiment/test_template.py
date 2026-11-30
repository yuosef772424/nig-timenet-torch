"""TEMPLATE — copy this file to test a new data provider, model provider or trainer backend.

1. Write the class next to its production module (``experiment/data.py``, ``experiment/models.py`` or
   ``experiment/trainers.py``) and register it there with one ``*.register`` line.
2. In a new test file, build the same ``options`` the pipeline passes:
   - data:     ``{"run": run}`` plus the provider's own keys
   - model:    ``{"run": run}``
   - trainer:  ``{"run": run, "checkpoint": False}`` (or the options the backend documents)
3. Call ``check_data_provider`` / ``check_model_provider`` / ``check_trainer_backend``. They run the whole
   interface, not one method, and raise the same contract error a caller sees.
4. Add one behavioural assertion: a shape, a value, or the effect of a setting.
"""

from nig_timenet_torch.experiment import DATA_PROVIDERS, TRAINERS, ExperimentSettings, build_experiment_model
from nig_timenet_torch.experiment.models import MODEL_PROVIDERS
from tests.experiment.contract_checks import check_data_provider, check_model_provider, check_trainer_backend
from tests.experiment.helpers import make_bundle, make_run


def test_every_default_seam_passes_its_contract_on_a_tiny_bundle(tmp_path):
    run = make_run(tmp_path)
    bundle = check_data_provider(DATA_PROVIDERS.get("arrays"), {"bundle": make_bundle()})
    model = check_model_provider(MODEL_PROVIDERS.get("architectures"),
                                 bundle, {"run": ExperimentSettings(run=run).run})
    check_trainer_backend(TRAINERS.get("dry_run"), model, bundle, {"run": run})
    assert build_experiment_model(ExperimentSettings(run=run), bundle) is not None
