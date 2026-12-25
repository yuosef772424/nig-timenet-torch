# ROADMAP — from a verified port to a finished, honestly evaluated model (owner 2026-11-02; rewritten H0c 2026-11-07)

Reading order: `CLAUDE.md`. ("Now" below is the current order; a model step also follows rule C6, gates before any
full training.) The port (`docs/BUILD_PLAN.md`, B1-B10) is done; R0-T4 are done (their text is in git history, STATUS rows
link the PRs); merged steps are moved verbatim to `docs/roadmap_archive.md`.

Goal: IMPROVE the model, then FINISH it professionally: meaningful confidence, sharp uncertainty, skill kept or
raised, every claim next to its trivial baseline, an honest final evaluation (holdout opened once, only when the owner
asks, rule C5), a model card, a versioned release, runs anyone can reproduce, docs a fresh session can follow. Work in
PyTorch. The TF project (`yuosef772424/crypto-signal-prediction`) is the frozen reference.

## Targets (every model step reports these on val AND test, per head; numbers, not adjectives)
- **T-profit (NORTH STAR, owner decision 2026-11-07: "I do not want the close itself; I want the model to be able to
  make profits in any way"):** profit after realistic costs (default 0.0008 PER SIDE, i.e. 0.0016 per round trip, the
  battery default `D-009`; the owner may correct it) from ANY use of the model outputs: close-direction trades, limit
  orders at the predicted high / low, the uncertainty as a trade filter and as position size, cross-sectional
  market-neutral ranking. Measured by the evaluation battery (`eval/battery*.py`) through the adapter
  (`eval/battery_adapter.py`), per seed, on val AND test, each use next to its trivial baselines (always up / down,
  shuffled, constant-offset limit, equal weights, last-candle momentum) and a dependence-aware CI (day-block
  bootstrap, `stats.metrics.block_bootstrap_ci`). Every variant tried (model, switch, rule, threshold) counts toward
  multiple testing: the CI level is `1 - 0.05 / n_variants`. Exploratory until the owner asks for strict confirmation
  (rule C5, F4). A use of the outputs is profitable only if it beats every baseline row AND its CI excludes 0 on every
  seed.
- **The targets below are MEANS, not goals:** T-skill, T-conf and T-sharp are diagnostics that explain WHY a model does
  or does not make profit (where the edge comes from, whether the uncertainty can be used). A step may not claim
  success on them alone, and may not reject a configuration on them alone when T-profit says otherwise; the protocol
  gates (gradient, confidence, uncertainty) stay as health checks before full training.
- **T-skill:** per head, rank IC within timestamp (across coins) and per-coin Spearman of prediction vs truth, next to
  its trivial baseline (rule C1): shuffled prediction for every head, and for high / low also the last bar's range
  (a volatility baseline: only the excess over it is skill). No regression beyond seed spread vs the baseline.
- **T-conf (confidence is meaningful):** across confidence deciles, the absolute error of the head's own prediction
  falls monotonically (Spearman of decile vs mean |error| <= -0.8), and the top-minus-bottom error gap exceeds its
  bootstrap CI, measured within coin so coin scale cannot fake it. A constant confidence scores 0 (trivial baseline).
- **T-sharp (uncertainty is sharp around the predicted value; corrected by the owner 2026-11-07):** PER HEAD (close,
  high, low; pass/fail for each), the predictive std in price units is smaller than the head's own predicted move
  from the last close, `|decoded pred_price - last_close|`, in >= 80 % of samples (owner example: high predicted +5 %
  above the close -> uncertainty ~2-3 %). At the same time the empirical coverage of the head's 80 % interval stays
  within 75-85 %. A zero std scores 1.0 on the share (trivial), hence the coverage condition. The earlier text
  ("width < pred_high - pred_low") was a wrong interpretation; `eval/target_report.py` computes the per-head version since T4b.
  Warning measured in H0c: even the true conditional distribution fails this on the close head (share 0.00; high /
  low 1.00), see `docs/MODEL_DEV_PROTOCOL.md` gate C; owner decision O-1 (CLOSED 2026-11-07: close-head T-sharp is informational only,
  never a target or a gate; high and low heads keep it).
- **Direction:** SUSPENDED for the high and low heads (owner): their sign / hit rate / up-down accuracy / class AUC
  is never evidence and never a selection metric. Direction is judged on the close head only, next to its trivial
  baselines (shuffled, constant, momentum sign, reversal sign).

## Now: the order of work (rewritten 2026-12-23, HC12)
Where the project stands: the walk-forward winner of the modular model lost on both unread periods (`docs/results/live-001.md`, `docs/results/seal-001.md`). A blind
audit named the design faults of that model; the repaired model ranks coins on new data and still does not pay (`docs/results/direct-001.md`,
`docs/results/directw-001.md`). The open question is whether a published cross-section model (MASTER) pays, and why.

| # | Step | State | What | Done when |
|---|---|---|---|---|
| W1 | Finish and read Round MASTERENS | done, `docs/results/masterens-001.md`, `docs/results/masterens-exam-001.md` | `docs/handoff/2026-12-22-masterens-runs.md`; from its own branch, `lab/xs` untouched | all 64 files exist and the round is read once by its registered rules |
| W2 | Owner decisions on the defaults | done (`docs/plans/2026-12-23-defaults-proposal.md`) | a new round copies `docs/jobs/template-rolling-direct.json`; open after it: PAYSCALED and SIZE in `docs/plans/IDEAS.md` | done |
| W3 | XCOIN: attention between the coins of a day in the repaired model | after W1 | row XCOIN of `docs/plans/IDEAS.md`: the one part MASTER has and the failed models lack | pre-registered, run beside the same model without it, read (rule C7) |
| W4 | Data pipeline v2 as the default | open | the open steps of `docs/handoff/2026-12-05-data-pipeline-v2.md` | the default switch has its decision record |
| W5 | Points left open by closed rounds | open | `docs/handoff/2026-12-23-open-points.md` | each is done or closed with a reason |

After W1 the next arms come from `docs/plans/IDEAS.md`, not from this file. The plan of November (N1 to N11, H7 to D2) is in `docs/roadmap_archive.md`.

## Approach
Every improvement is a registered switch whose default reproduces today (rule B1, decision file for every new
default). Before any full training the configuration passes the protocol gates (gradient, confidence, uncertainty) on
synthetic, shuffled-label and small real data, 3 seeds. A comparison is named arms (the baseline arm among them) x
>= 2 seeds on one commit, then the same arms walk-forward (`docs/PHILOSOPHY.md` section 2); a gain is ablated one
switch at a time, a failure is diagnosed (model doctor) before anything is changed. Tests stay fast (E3).

Step header: change type, size (S < ~150 changed lines, M ~150-500, L more), agent kind (**builder** = clear spec,
the cheaper agent model suffices; **researcher** = open question, a stronger agent model, says why). `r` = a Colab run
plus its reading in the next session.

## Finish (when a model has passed its gates and an unread period)

### F1 — reproducible runs and versioning (`feat` + `docs`, M, builder)
- Semantic version in `pyproject.toml` + a CHANGELOG; a `reproduce` job that re-runs a recorded job spec (commit +
  settings + artifact fingerprint) and compares the outputs (CPU fixture: identical; GPU: documented tolerance);
  environment lock (requirements lock + torch / CUDA / GPU recorded, as rule E1); a results index under docs/results.
- Acceptance: a test reproduces the fixture baseline byte-identically from its recorded spec.

### F3 — model card and fresh-session docs (`docs`, S-M, builder)
- `MODEL_CARD.md` (under docs): intended use, data and its seals, architecture, training, every target with trivial
  baselines and seed spread, calibration, known failure modes (memorization findings, close-head T-sharp), limits.
  README quickstart a fresh session can follow from zero (setup, fixture run, smoke job, gate job, full job).
- Acceptance: a fresh session following only README + STATUS runs the fixture and the gate job without asking.

### F4 — final honest evaluation (`exp`, M, researcher with the owner) — ONLY when the owner asks (C5)
- A pre-registration card committed BEFORE opening: frozen commit, model, metrics, accept rules, the holdout
  definition (the 183 sealed coins excluded from the artifact and / or bars after the 2026-10-01 time seal; B-022:
  TF results are not a clean holdout). The holdout is opened ONCE; the result is published whatever it says.

### F5 — release v1.0.0 (`docs`, S, builder)
- Tag, release notes, the frozen model artifact on Drive with its hash and model card, archive merged branches
  (`feat/ar-stream` as `archive/feat-ar-stream`), STATUS / handoff final state.

## Later (in this order unless R-REVIEW reorders)
1. Slot panel (the panel half of I4): top-N coins as one sample, anonymous ordered slots. Check TF
   `failure_registry.csv` F-0035 first.
2. I7 ar-stream experimental package: only if the confidence gate fails for every method of protocol section 4, or
   the owner asks (`docs/hardening/BRANCH_AR_STREAM.md` lists its required fixes).
3. Strict validation of the market-neutral portfolio (realistic costs, forward data), only when the owner asks.

### R-REVIEW (every 5 merged PRs, S)
Per rule F3.

## Using the TF project for follow-up
- Read-only by default: `docs/research/failure_registry.csv` (check `reopen_if` before repeating an idea), the
  decisions and results folders, the holdout lock, the data pipeline, and `docs/research/hardening/bottlenecks.csv`
  (its open rows were carried over here as B-001..B-005).
- Allowed writes there: the T2 export tool, a failure-registry row when an idea tested here fails, and a note in
  its STATUS that model work moved here.
