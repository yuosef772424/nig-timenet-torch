# Pre-registration: the modular model on the real 4 h walk-forward (N11, MX4 / MX7 real; owner 2026-12-06)

Written BEFORE any number of these jobs is read (`docs/PHILOSOPHY.md` section 2, step 1). Exploratory (rule C5).
Owner message 2026-12-06: "run the experiment" (the bridge to a Colab T4 was given). Smoke `modular-rolling-smoke-002`
passed (2 folds, finite outputs); gates `modular-gates-001` ran before the arms (their report is read with the arms).

## The question
Does the modular model with the panel recipe read the real 4 h panel at least as well as the reference panel model,
and does a stage the owner asked for (the trunk's difficulty objective, routed experts with the market router) add
to it? E5 says (`docs/results/mx7-e5-001.md`): the recipe reads a stable signal; the experts did not help on a
regime-flipped one (H9: experts are side arms).

## Arms (one commit, artifact `preprocessing_output_1` (4 h), input fingerprint b1b981d1...)
| arm | architecture | presets / overrides |
|---|---|---|
| R0 (reference) | nig_timenet_v2 | `encoder gru`, `cross_input relative` (= `panel-rolling-ref-003`) |
| R1 | modular | `relative`, `gru` (uncertainty and confidence towers detached: the default) |
| R2 | modular | `relative`, `gru`, `difficulty` |
| R3 | modular | `relative`, `gru`, `moe4`, `market` |

All: entry `rolling`, expanding, train 1095 D, test 180 D, step 180 D, embargo 2 D, 7 folds, seeds 0 and 1,
`split.cross_section` with the 100 longest-listed coins, at most 100000 rows per split (the T4 budget; the reference
ran 400000 on an L4: R0 is re-run here on the same budget), batch 512, lr 3e-4, 8 epochs, patience 3,
`cross_section_loss rank_ic`, selection `val_rank_ic_reg`, day metrics on.

## Metrics
1. Close rank IC by timestamp per fold and seed (`rolling_folds.csv`), and across folds.
2. T-profit: the pooled test days per seed (`pooled_days_seed_<s>/panel_report.md`), the absolute and the neutral
   books net of 0.0008 per side, next to every day-metric baseline, day-block CI.
3. Diagnostics: high / low rank IC, 80 % coverage, share predicted up, router load and entropy per fold (R3),
   the difficulty head's rank correlation with |error| (R2).

## Accept rules (fixed now)
- **Not worse than the reference (R1):** close rank IC not below R0's in more than 4 of 7 folds on both seeds and the
  pooled mean difference within twice the seed spread. Refuted otherwise (the modular model then reads less).
- **A stage helps (R2, R3 against R1):** close rank IC above R1 in >= 5 of 7 folds on both seeds, and the pooled mean
  difference larger than twice the seed spread. Kept as a switch either way (off by default, rule B1).
- **Profit:** an arm's book beats every day-metric baseline on the pooled days with a CI that excludes 0, on both
  seeds. A failed arm gets the C7 reading before the next arm.

## Amendment (owner 2026-12-06, before any arm started): one fold, two seeds
The owner asked for one fold with two seeds (time). Every arm runs fold 0 only (`max_folds 1`: train the first 1095
days, test the next 180), seeds 0 and 1; everything else as above. With one fold the fold-count rules cannot be
applied; they become, on this fold: **not worse** = R1's close rank IC not below R0's by more than twice R0's seed
spread; **a stage helps** = R2 / R3 above R1 on both seeds by more than twice R1's seed spread; **profit** as above on
the fold's test days. One fold is one market period: every outcome is a look (C5), not a result, and the 7-fold
walk-forward stays the test that decides.

## Round 2 (written after R0-R3 were read, before R4 started)
R1-R3 read the close mean with a NEGATIVE rank IC on VAL and TEST (both seeds), while R0 is positive and the modular
high / low rank IC are far above R0's (reading: `docs/results/mx-real-4h-001.md`). Named cause: with
`heads.ordered_means` (the default) mu_high = mu_close + softplus and mu_low = mu_close - softplus come from one Linear
on one mean tower, so the large, easy high / low rank-IC terms move mu_close, and the selection metric
(`val_rank_ic_reg`, the mean over the three targets) cannot see a negative close.
- **R4** (`modular-rolling-r4-001`): R1 with `heads.ordered_means false`; same fold, seeds, budget.
- **Confirmed** if the close rank IC on TEST is > 0 on both seeds and above R1's by more than twice R1's seed spread.
  **Refuted** if it stays <= 0 on both seeds (the cause is elsewhere: the tower, the trunk or the stem).
- A look (C5), like every arm here.
