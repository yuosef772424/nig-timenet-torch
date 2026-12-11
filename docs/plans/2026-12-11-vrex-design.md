# V-REx design: a loss that penalises regime-dependent edges (owner + lead, 2026-12-11; design only, no training yet)

Status: DESIGN. The owner (21:10): "start designing V-REx but postpone the training; we have over-trained. I think I
already designed it: a loss per day". Training waits for the owner's go.

## Why (the evidence that asks for it)
- **Fold 4 (TEST from 2025-01-01) is the common failure.** Every arm of this audit loses it or is weakest there: GRU7,
  PLE, SLOT, WSTD7 (both seeds), ADDSTD (ensemble -0.002), and e8 sized equally (`c2-gbm-001.md`).
- **The rank IC turns negative exactly there.** In WSTD7 it reaches -0.06 in folds 4-5: the model learns a relation
  that holds in 2022-24 and reverses in 2025.
- **Seeds disagree more when the model has more ways to fit.** ADDSTD's seed gap is twice Y365's. This is
  underspecification (D'Amour et al. 2020, "Underspecification Presents Challenges for Credibility in Modern Machine
  Learning"): many solutions fit TRAIN equally well, and they differ out of sample.
- **The owner's diagnosis (2026-12-11):** "the penalty should steer the model in the right direction".

## The owner's version: DW1 (2026-11-20, `trainer/day_weights.py`, `docs/results/dw1-001.md`)
DW weights every UTC day by its measured loss: balance the days, then `exp(strength * z)` of the day's robust z-score,
capped at 5x. It is a Group-DRO-like reweighting with days as groups.

**What it showed:**
- It did what it was told, but the "failure" it measured was the day's volatility. The day weight correlates 0.93 with
  the day's dispersion, because the NIG NLL of a wide day is high whatever the model does.
- It therefore trained mostly on wild days. The ranking on calm days fell, and rule 1 failed. The long book gained on
  wild days, but within the seed spread.
- Its own next hypothesis H1 was a scale-free failure signal (the day's rank-IC shortfall). It was never run.

So the owner did design the core idea: weight the training by where the model fails, per time group. V-REx keeps that
idea and changes the four things DW1's reading points to.

## What V-REx changes (Krueger et al. 2021, "Out-of-Distribution Generalization via Risk Extrapolation")
| | DW1 (owner, 2026-11-20) | V-REx (this design) |
|---|---|---|
| group | the UTC day (about 23 coins x 6 bars: a noisy risk) | the **regime environment**: a half-year of the TRAIN window (6-12 environments per fold) |
| risk measured | the NIG NLL (its level is the day's volatility) | the **rank-IC loss** `1 - IC` per timestamp, averaged per environment: scale-free (DW1's H1) |
| what is optimised | weighted mean loss: hard groups weighted up (a convex mix, so it can only interpolate) | mean loss **+ beta x Var_e(R_e)**: a group whose loss is BELOW the mean gets a NEGATIVE extra weight, so V-REx extrapolates beyond the mix of training regimes |
| what the gradient prefers | fitting the hard days | relations whose usefulness is the **same in every regime** (an edge that works in one regime and not in another raises Var_e and is penalised) |

The gradient of the penalty is `sum_e 2 beta (R_e - mean R) grad R_e`. Each environment's loss is weighted by
`1 + 2 beta (R_e - mean R)`, so it is the owner's day weighting with signed, linear weights per regime, on a
scale-free loss.

## The design
**Environments.** `env_span` (default "180D"): each TRAIN row's environment is the half-year of its timestamp,
counted from the fold's train start. VAL and TEST rows have no environment: the penalty is a training term only, and
rule C3 (validation unweighted) holds.

**Risk per environment.** For every timestamp group g in a batch, the existing rank-IC term gives `1 - corr_g`
(`trainer/cross_section_loss.py::group_correlation` already computes `corr_g` per group; it only needs to return the
vector). R_e is the mean of `1 - corr_g` over the environment's groups.

**The estimate (the batches are too small for Var_e within one batch).** Y365's batches hold about 22 timestamps, so
with 6-12 environments each holds 2-4 timestamps, and the in-batch variance would be mostly noise. So:
- keep an EMA of every environment's risk, R̄_e (momentum 0.9, updated from each batch's groups of that environment,
  no gradient);
- the penalty in a batch is the linearised V-REx `beta * sum_e 2 (R̄_e - R̄) * R_e,batch`, which has the same
  gradient as `beta * Var_e(R_e)` at the EMA point (`R̄` is the count-weighted mean of the R̄_e);
- it adds to the existing cross-section term, and it is switched off for the first `warmup` epochs (default 1, as
  Krueger et al. anneal beta: the model first learns, then is pushed toward invariance).

**Settings** (a new `TrainSettings.vrex`, None by default: every existing run unchanged):
`{"beta": 1.0, "env_span": "180D", "momentum": 0.9, "warmup": 1, "loss": "rank_ic"}`.

**Where in the code:**
- `trainer/cross_section_loss.py`: `group_correlation(..., per_group=True)` returns the per-group corr and the mask.
- A new `trainer/vrex.py`: `VRexState` (the EMA buffers, saved in the checkpoint) and `vrex_term(per_group_loss,
  group_env, state, beta)`.
- `trainer/trainer.py::compute_losses`: the term beside `cross_section_loss`, logged as `stats["vrex"]` and
  `stats["vrex_env_spread"]` (max R̄_e - min R̄_e, the quantity to watch).
- `workflow/run_train.py`: the env id of every TRAIN timestamp (from the dataset's times, as `day_groups` is built
  for DW1), passed like `day_groups`.
- The stacked trainer (`trainer/ensemble.py`): every seed gets its own EMA. It is vmap-safe because `group_correlation`
  is already written out of place.

## The cheap tests first (CPU, no GPU training; the owner's "postpone the training")
1. **Unit:** the penalty's gradient equals the gradient of `beta * Var_e` on a toy batch with the EMA set to the
   batch's own risks. The signed weights are checked directly: an environment below the mean gets a negative extra
   weight.
2. **Known answer (E1 style, planted, CPU, about 10 minutes):** a synthetic panel with two signals.
   - S_inv predicts the cross-sectional rank with the same sign in every half-year.
   - S_spur predicts it more strongly, but its sign flips in the last TRAIN environment and in TEST.
   - Plain training must lean on S_spur and lose on TEST; V-REx must lean on S_inv.
   - **Refuted** if V-REx's TEST rank IC is not above plain training's on 2 seeds, or if its weight on S_inv
     (the slope of the score on S_inv) does not rise.
3. **Read-only on real data (CPU):** for Y365's trained models (no retraining), the per-half-year TRAIN rank IC per
   fold. If the 2024 half-years already show the 2025 reversal, V-REx has something to act on. If every TRAIN
   environment looks alike, V-REx cannot see fold 4's shift, and the design says so before any GPU hour.

## The training round (NOT run until the owner says so; drafted here so it is ready)
**Round VREX:** ADDSTD (the PROMISING arm) with `train.vrex` at its defaults, against ADDSTD itself.
- 7 folds x 3 seeds each (3 because ADDSTD's seeds disagree), stacked trainer, one T4.
- PASS needs: the Round ENC rule against Y365; fold 4's ensemble E5 > 0 outside the seed spread; and a seed gap no
  larger than ADDSTD's.
- Printed, counted for nothing: `vrex_env_spread` per epoch, the per-environment TRAIN IC.

## Risks, named before any run
- **A regime the training window has not seen.** V-REx only removes relations that already change between TRAIN
  environments. If the 2025 reversal has no precedent in 2019-24, V-REx cannot anticipate it. Test 3 measures this
  first.
- **Beta too high.** The model can equalise the environments by getting worse everywhere (all R_e equal at a high
  level). This is watched through the mean TRAIN IC and VAL. Beta is fixed in the pre-registration and not tuned on
  TEST.
- **Too few timestamps per environment early in training.** The EMA handles the noise, and the warmup avoids
  pushing a model that has not learned yet.
- **DW1's failure mode.** That was volatility masquerading as failure. Here the risk is the scale-free rank-IC loss,
  so a wild half-year does not get a high risk just for being wild. Test 2 includes a high-volatility environment
  with no signal change to check this.
