# Plan — Modular experiments (owner task 2026-11-30)

Status: in progress
Branch: `refactor/modular-experiments` (base: `registers/collect-20261130-1705`, the newest branch; it is `main` plus
the collected register rows). `main` is never touched.

## Why

The owner will try many short experiments (another trainer, another model, another data source) and wants each switch
to be a small configuration edit instead of an edit inside the training code. The request is a flexibility refactor,
not a behaviour change.

## What the read of the current code showed

Already present and reused (not rebuilt):

- Models: `model/architectures.py` (`ARCHITECTURES` registry, `ModelSettings`, `build_model`) and
  `model/contract.py` (`ModelContract`, `contract_of`, `check_contract`). The trainer does not build the model.
- Data: `data_io/loading.py` (`LoaderSettings`, `load_dataset`) and `docs/DATA_ARTIFACT_CONTRACT.md`; the workflow
  turns a loaded artifact into `(x, y)` in `workflow/flat_run.py:flat_inputs` after `workflow/run.py:prepare`.
- Trainer pieces: `Trainer.compute_losses`, `train_step`, `evaluate`, `fit` and the helper modules
  (`schedules`, `targets`, `tasks`, `fit_state`, `checkpoint`, ...). But the whole trainer cannot be replaced through
  settings, and there is no named data-provider seam above `load_dataset`.
- Tests: 234 files. Baseline on Colab before any edit:
  `4 failed, 1463 passed, 2 skipped, 207 deselected` in 180 s. The four are environment-only: three Colab device tests
  assume a CPU-only VM while this VM has a GPU, and `test_review_counter_is_derived_from_the_merge_history` needs full
  git history (the checkout is shallow). No code failure.

Gaps this task fills:

1. No `TrainerBackend` seam: `workflow/run.py` and `jobs/` call `Trainer` directly.
2. No named `DataProvider` seam: a new source means editing workflow code, not selecting another provider.
3. No contract tests that every provider/model/trainer implementation can run.
4. No entry point that composes data + model + trainer from one configuration.
5. No per-optimizer-step learning-rate schedule (the owner's second request).

## Design

### New package `src/nig_timenet_torch/experiment/`

- `contracts.py`: `DatasetBundle` (train/val/test `SplitData`; target keys, price targets, feature names, extra
  channels, timeframes, base timeframe, normalisation label, source), and Protocols `DataProvider`, `ModelProvider`,
  `TrainerBackend`, plus `TrainerComponents` and `TrainingResult`. One `validate_bundle` that lists every problem at
  once (`DataContractError`, `ModelContractError`, `TrainerContractError`).
- `data.py`: `DATA_PROVIDERS` registry. `ArtifactDataProvider` wraps the existing `workflow.run.prepare` (so it uses
  the same loader, split, purge, retarget and input builder as today). `ArrayDataProvider` loads an in-memory bundle
  (tests, small experiments without a file).
- `models.py`: `MODEL_PROVIDERS` registry. `ArchitecturesModelProvider` wraps `flat_run.model_settings` +
  `model.architectures.build_model`; architecture changes remain `run.model.architecture`.
- `trainers.py`: `TRAINERS` registry. `TorchTrainerBackend` wraps the existing `Trainer` and exposes its independent
  pieces (`objective`, `step`, `evaluate`, `loop`) as `TrainerComponents`, so a caller can use one piece without the
  rest. A different trainer = a class with `fit`/`components` registered under a new name.
- `spec.py`: strict `ExperimentSettings` (`run: RunSettings`, `data_provider`, `data_options`, `model_provider`,
  `model_options`, `trainer`, `trainer_options`). `from_dict` raises on unknown keys (core config rules).
- `pipeline.py`: `run_experiment(settings, out=None)` — provider -> validate -> model -> validate -> trainer -> fit.
  All switching is configuration only.

### Per-step learning rate (owner's follow-up)

- `trainer/schedules.py`: `PerStepLrSettings` and `per_step_lr(settings, step)`, implementing the owner's formula
  `lr = floor + (base - floor) * (1 - step / total_steps)` (their `0.005 * (1 - it/STEPS) + 0.0002`).
- `FitSettings.lr_per_step: PerStepLrSettings | None = None`. Default `None` leaves every existing run bit-identical.
  When set, `_train_epoch` writes the scheduled lr to every optimizer group before each optimizer step; the history
  keeps `lr` (first step of the epoch) and adds `lr_end` (last step of the epoch). Resume is safe because the value is
  a pure function of `(epoch, step, total_steps)`.
- The run identity leaves the field out at its default (`trainer/identity.py` switch table), so existing checkpoints
  keep their fingerprint. Setting the schedule changes the identity, as a changed learning rate must.

### Decisions and rejected alternatives

| Decision | Why | Rejected alternative |
|---|---|---|
| Add `experiment/` as a composition seam, keep `workflow/` and `Trainer` as the default implementation | Zero behaviour change; the existing 1463 passing tests keep exercising the same code paths | Rewriting `Trainer.fit` as a new loop: high risk to parity/resume tests for no user-visible gain |
| Providers take a plain `options` mapping | Stateless registry entries; one implementation can serve a file, an in-memory bundle or a test | Stateful provider objects configured at import: hidden state and import-order coupling |
| Data contract validates the bundle, not the source | A new source only has to produce the same bundle; the same validator gives the same clear error | Validating each source separately: duplicated messages and drifting checks |
| Model selection stays in `ModelSettings.architecture` | Already registered, tested and pinned; a second selector would duplicate | A new model registry inside `experiment/`: two sources of truth |
| Per-step LR is opt-in and default-off | The refactor must not change behaviour; the owner can enable it from the experiment config/notebook | Making it the new default: silently changes every existing run and its identity |
| New notebook imports the package | Rule G6 of this repo and the owner's instruction "do not copy project code into the notebook" | Pasting functions into cells: drift and untested notebook logic |

## Stages (each with its tests, each in its own commit)

1. Plan (this file).
2. Contracts + registries + data providers + tests.
3. Model provider + trainer backend + components + config-driven pipeline + tests.
4. Per-step learning-rate schedule + tests.
5. Contract tests and the copyable template.
6. Documentation: architecture, recipes, changelog, handoff, README; regenerate `docs/MAP.md` and `docs/INDEX.md`.
7. New Colab notebook `notebooks/modular_experiments.ipynb` (one setup cell, tests cell, training cell).

## Verification

- Before edits: baseline recorded above.
- After each stage: the touched tests, then the full fast suite on Colab.
- The four environment failures are reproduced before and after; they are reported as environment, not hidden.
- Additional final pass with `CUDA_VISIBLE_DEVICES=""` to prove the three device tests pass on a CPU view, and with a
  full-history fetch for the docs counter when possible.
- Lint: `ruff check src tests tools`.

## Acceptance criteria mapping

| Requirement | Where |
|---|---|
| Existing tests stay green | full suite, same four environment failures only |
| Swap trainer by config (proved by a test) | `TRAINERS` + `tests/experiment/test_trainer_contract.py` |
| Swap data source by config (proved by a test) | `DATA_PROVIDERS` + `tests/experiment/test_data_contract.py` |
| Swap model by config (proved by a test) | `run.model.architecture` + `tests/experiment/test_model_contract.py` |
| Contract test for every new implementation + template | `tests/experiment/contract_checks.py`, `tests/experiment/test_template.py` |
| Behaviour unchanged | default providers/backends call the same code; per-step LR off by default |
| Docs (architecture, recipes, changelog, handoff, README) | `docs/MODULAR_EXPERIMENTS.md`, `docs/MODULAR_RECIPES.md`, `docs/CHANGELOG_MODULAR.md`, `docs/handoff/`, `README.md` |
| Colab notebook, imports only | `notebooks/modular_experiments.ipynb` |

## Out of scope

- No change to the loss, targets, optimiser, schedules (other than the opt-in per-step LR), data pipeline, or any
  default of the existing workflow.
- No deletion of existing files.
- No holdout / real full training run is started by this task.

## Risks

- A new package touches `tests/build_map.py` (registry scan imports every module): cards are added and the generated
  map/index are refreshed.
- `Trainer` per-step LR is a new field in `FitSettings`; the default is removed from the identity hash so existing
  checkpoints and pinned fingerprints stay valid.
- The Colab VM has torch 2.14.1 while `pyproject.toml` asks for `>=2.15,<2.16`; tests are run without dependency
  resolution (`--no-deps`) as the repo's notebook does. This is recorded, not changed here.
