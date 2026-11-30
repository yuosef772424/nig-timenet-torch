# Handoff — modular experiments (owner task 2026-11-30)

Status: **open** (the refactor layer is built and locally tested; docs, notebook and the full Colab suite remain)
Branch: `refactor/modular-experiments`
Base: `registers/collect-20261130-1705` (the newest branch; it is `main` plus three collected register docs).
`main` was not touched.

## Commits on this branch

- `cd01e5e` docs: plan modular experiments refactor (`docs/plans/2026-11-30-modular-experiments.md`)
- `126a858` feat(experiment): add provider and trainer seams with opt-in per-step lr (code, tests, `docs/MAP.md`)

## Why this work exists

The owner wants to try another trainer, another model and another data source later, each by changing a setting. The
plan and the decisions with rejected alternatives are in `docs/plans/2026-11-30-modular-experiments.md`. Read that file
first.

## What is done

New package `src/nig_timenet_torch/experiment/`:

- `contracts.py`: `DatasetBundle` / `SplitData`, Protocols `DataProvider`, `ModelProvider`, `TrainerBackend`,
  `TrainerComponents`, `TrainingResult`, and `validate_bundle` (lists every shape / dtype / row / metadata problem at
  once with an actionable message).
- `data.py`: `DATA_PROVIDERS` registry; `ArtifactDataProvider` (reuses `workflow.run.prepare`, so loader / split /
  purge / retarget / inputs are the existing code) and `ArrayDataProvider` (in-memory bundle).
- `models.py`: `MODEL_PROVIDERS` registry; `ArchitecturesModelProvider` (reuses `flat_run.model_settings` +
  `ARCHITECTURES.build_model`; architecture is still `run.model.architecture`), plus `validate_model_outputs`.
- `trainers.py`: `TRAINERS` registry; `TorchTrainerBackend` (the existing `Trainer`, and `components()` exposes
  objective / step / evaluate / loop for partial use) and `DryRunTrainer`.
- `spec.py`: strict `ExperimentSettings` wrapper (`run: RunSettings` + the three selector names and their options).
  The selectors are deliberately NOT added to `RunSettings` / `TrainSettings` (those are hashed into `RunIdentity`
  and pinned by tests).
- `pipeline.py`: `run_experiment` = data -> validate -> model -> validate -> trainer -> fit.
- `workflow/flat_run.py`: added the public `trainer_for_model` (separates model construction from trainer
  construction; `make_trainer` is unchanged).

Opt-in per-optimizer-step learning rate:

- `trainer/schedules.py`: `PerStepLrSettings` + `per_step_lr`, formula
  `floor + (base - floor) * (1 - step / total_steps)` (the owner's `0.005 * (1 - it / STEPS) + 0.0002`).
- `trainer/trainer.py`: `FitSettings.lr_per_step` (default `None` = old behaviour); when on, the lr is written to every
  optimizer group before each step and the history gets `lr` (first step) and `lr_end` (last step).
- `trainer/identity.py`: `lr_per_step=None` is left out of the identity hash, so existing checkpoints keep their
  fingerprint. Setting it changes the identity (a changed lr must).

Tests added under `tests/experiment/` (contract validation, data/model/trainer swap by config, per-step lr, and the
copyable `test_template.py`; reusable checks in `contract_checks.py`).

Documentation added in this handoff commit: this file and `docs/results/train-val-gap-reading-001.md` (the owner's
question about train vs validation).

## Verification actually run

Local Windows Python 3.12, `PYTHONPATH=src` (torch 2.13.0 CPU, not the project's 2.15 range):

- `pytest -q tests/experiment tests/trainer/test_schedules_parity.py tests/trainer/test_fit.py
  tests/trainer/test_identity.py tests/trainer/test_trainer_config_pins.py` -> **99 passed**.
- `ruff check` on every touched file -> **All checks passed**.
- `python -m tests.build_map` and `python -m tools.build_index` -> rewritten; `test_map_is_fresh` and
  `test_docs_index.py` -> 6 passed.
- A direct smoke on an in-memory bundle: `dry_run` and `torch` through `run_experiment`; per-step lr history
  `(0.005, 0.0038)` then `(0.0026, 0.0014)` for 2 epochs x 2 steps.

Colab baseline **before** the edits (torch 2.14.1 + CUDA, after installing `pandas-ta-classic`, scikit-learn,
matplotlib, ruff): `4 failed, 1463 passed, 2 skipped, 207 deselected` in 180 s. The four are environment-only:

- `tests/colab/test_device.py::test_real_torch_cpu_smoke_and_device_json`,
  `tests/colab/test_job_contract.py::test_a_gpu_job_whose_device_json_says_cpu_fails_validation`,
  `tests/colab/test_session.py::test_a_cuda_expectation_on_a_cpu_vm_raises_after_the_failure_is_on_file`: these assume
  a CPU-only VM; this Colab has a GPU. Re-run with `CUDA_VISIBLE_DEVICES=""` to prove them.
- `tests/test_docs_claims.py::test_review_counter_is_derived_from_the_merge_history`: the Colab clone was shallow;
  fetch full history or accept this one.

The full suite has **not yet been run on Colab after** commit `126a858`; that is the first next step.

## What remains (in order)

1. **Colab sync and full suite.**
   - Push the branch (this commit and the next ones) and in Colab: `git fetch origin && git checkout
     refactor/modular-experiments && pip install -e . --no-deps`.
   - `python -m pytest -q`; compare with the baseline above. Fix only real failures.
   - Optional clean view: `CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/colab` and a full-history fetch for the
     docs counter.
2. **Docs still required by the task:**
   - `docs/MODULAR_EXPERIMENTS.md` — architecture, the three seams, the trainer joints and who calls whom, decisions.
   - `docs/MODULAR_RECIPES.md` — short recipes: replace trainer / data / model, add a test.
   - `docs/CHANGELOG_MODULAR.md` — what changed and what did not.
   - `README.md` — the repository has none; add install, tests, notebooks, and a pointer to the modular layer.
   - Regenerate `docs/MAP.md` and `docs/INDEX.md` after the docs land (`python -m tests.build_map`,
     `python -m tools.build_index`).
3. **New Colab notebook** `notebooks/modular_experiments.ipynb`: ONE setup cell with `ExperimentSettings` (data
   provider + path, model architecture, trainer, per-step lr), one tests cell, one training cell. Import the package;
   copy no project code.
4. **Final review** of the diff, then commit/push and (if asked) open a PR with the B1 behaviour section. This work
   changes no default behaviour; the per-step lr is opt-in.

## Known issues / risks for the next session

- The `ExperimentSettings` selectors are outside `RunSettings` on purpose; do not move them into the hashed settings.
- `TorchTrainerBackend` checkpoints to `run.run_dir` only when the bundle has an artifact manifest. An in-memory
  bundle must pass `trainer_options={"checkpoint": False}` (the tests do).
- `model.validate` currently requires the output keys of both `nig_regression` and `binary_classification` for every
  target. A model with only one head kind needs a parameter here (the artifact/default model emits both).
- `fit` with `lr_per_step.total_steps=None` derives the total from `epochs x steps/epoch`; a resumed run whose epoch
  budget grows should set `total_steps` explicitly in the experiment config so the trajectory does not move.
- The artifact-provider test uses the signed `art` fixture (`tests/experiment/conftest.py`); the unsigned fixture
  hits the packaged holdout-lock hash check, which is an existing repo/environment condition, not this change.
- Colab has torch 2.14.1 while `pyproject.toml` asks `>=2.15,<2.16`; tests are run with `--no-deps` (the repo's own
  notebook does the same). This was recorded, not changed.
- Never write the Colab bridge token or tunnel URL into a file (project rule).
- The Colab quick tunnel used in this session ended (the hostname no longer resolves). Start a fresh Colab runtime,
  run its bridge cell, and connect the new URL/token before running the suite there. Local Windows tests above are
  the evidence so far.

## The train-vs-validation question (already written up)

`docs/results/train-val-gap-reading-001.md` reads the existing runs: the logged train loss is `train()` mode while
validation is `eval()` mode; a lower average loss is not skill (high/low mostly track a HAR volatility baseline and the
close rank IC is small); the effective sample is much smaller than the row count because windows overlap and coins share
a market factor; validation is a later regime; and AdamW weight decay is effectively a no-op. The recorded panel runs
actually under-fit, while the staged smoke shows the classic gap sign — so the first next measurement is the eval-mode
train-subset gap (H-M8), not a new architecture.
