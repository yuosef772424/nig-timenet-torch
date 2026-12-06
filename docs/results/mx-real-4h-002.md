# Branched training on the real 4 h panel, one fold, two seeds: the isolation holds, the decision head never trades, the trunk loses what the towers need (a look, rule C5)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, round 3, written before either arm ran.
Runs:
- Commit 78dfb81 (handoff da2d0a6), Colab T4, artifact `preprocessing_output_1` with path labels K = 5
  (`/content/art1_path`, fingerprint 1c0b8137...).
- Fold 0 of the expanding walk-forward: TEST 2023-01-12 .. 2023-07-05, 23989 rows. 100000 rows per split cap
  (94479 train windows), 8 epochs, selection `val_rank_ic_min_reg` in both arms.
- Outputs: `MyDrive/nig_timenet_runs/modular-rolling-r{5,6}-001/out`.
- Branch audits: `.../train/fold_000_seed_*/ckpt/branch_audit.json`.

The R5 smoke (20000 rows, 1 epoch) had passed the audit on the GPU first. Each full arm took 6-8 minutes.

| arm | close rank IC TEST, seed 0 / 1 | high / low rank IC (label units) | best epoch | sign(mu) book, net day mean | decision: long / short / flat |
|---|---|---|---|---|---|
| R6 control (R4 recipe, min selection) | 0.0720 / 0.0685 | 0.47 / 0.53, 0.47 / 0.52 | 7/8, 4/7 | -0.148 % / -0.144 % | (no head) |
| R5 branched | 0.0444 / 0.0398 | 0.10 / 0.14, 0.10 / 0.17 | 8/8, 8/8 | -0.158 % / -0.176 % | 0 / 0 / 1.00 on both seeds |

Baselines, metric 1 net on the same TEST days: always_long -0.131 %, last_bar_asymmetry -0.131 %. Cost 0.0008 per
side.

## Pre-registered rules
- **Reading 1 (rank IC):** the expectation holds: R5 is lower.
- **Accept rule "R5 keeps the reading": refuted.** R5's close IC is 0.028 below R6's mean. Twice R6's seed spread is
  0.007.
- **Accept rule "the decision head trades": refuted.** Its flat share is 1.00 on both seeds, so it books no trade.
- **Reading 4 (branch audit):** it passes on both seeds.
  - Every objective's gradient stays inside its branch.
  - The trunk is reached only by the `trunk` (difficulty) objective.
  - No model extra loss is present.
  - The owner's isolation rule held in the real run, not only in the tests.
- **Selection change (H11, R6 vs R4):** nothing changes. Close is 0.072 / 0.069 against R4's 0.068 / 0.069, and
  high / low are within 0.02.

## What the model learned
- **Isolation as built:**
  - The trunk learned the sample difficulty. Its head ranks the close |move| at 0.39 / 0.39 inside the timestamp, and
    the realised high excursion at 0.43 / 0.43.
  - The heads learned only from that representation, detached.
- **Close (R5):** the mean still ranks the coins the right way, at +0.044 / +0.040. That is about 60 % of R6.
  - The trunk was never asked for direction, yet the direction the towers read is still there in part.
- **High / low (R5):** 0.10 / 0.14-0.17 in label units, against 0.47 / 0.52 in R6. This is the large loss.
  - The difficulty representation holds volatility: it ranks the realised excursion at 0.43.
  - So what the high / low labels need beyond volatility is lost. The label is measured from the coin's own last high
    / low, not its close.
- **Timidity measures (plan 3.3):**
  - sd(mu) / sd(y) is 0.083 / 0.077 for R5, against 0.095 / 0.086 for R6.
  - The share of rows with |mu| above the round trip is 0.33 / 0.28 for R5, against 0.27 / 0.22.
  - Median sigma / |y| is 2.35 / 2.16 for R5, against 2.85 / 2.79: R5's uncertainty is tighter.
  - The mean is not bolder; the separate uncertainty branch is less wide.
- **Decision head:**
  - p_flat is 0.997 / 0.998 on average over TEST rows.
  - Its small lean, p_long - p_short, runs against the mean (Spearman -0.17 / -0.19 with mu).

## Where it is right and where it fails
- **R5's close ranking:** relative rank IC +0.044 / +0.040, hit 0.507 / 0.503.
  - It fails as a book in both directions: the absolute sign book loses more than R6.
- **The decision head:** it fails everywhere in the same way, because it is flat on every row. No regime, coin or day
  gets a position.

## The samples it failed on
- The decision head refuses every row, so it has no failing subset to read.
- The rows a perfect long would have been rewarded on make the problem visible. On the artifact (304362 rows), a long
  is penalised 0 on 44.6 % of rows and the full 1.0 (never back above entry + cost within 5 bars) on 28.2 %.
  - The model's skill cannot sort those apart well enough: its close rank IC is 0.04, and its hit is 0.50.

## Bias
- **R5:** the up share is 0.68 / 0.71. The per-day correlation of the mean mu with the market's move is +0.01 / +0.05:
  R5 holds a constant long lean, not a market bet.
- **R6:** a market bet, as R4 was: per-day correlation -0.64 / -0.61, with an up share of 0.62 / 0.66.

## Selective use
- On the top 10 % of rows by |mu| / sd, the net day mean is:
  - R5: -0.240 % [-0.359, -0.132] and -0.105 % [-0.269, +0.081];
  - R6: -0.106 % and -0.046 %, with CIs across 0.
- None is above 0.
- The decision head's own selection (the non-flat rows) is empty.

## Why it failed
Two failures, each with one named cause.
- **The decision head is flat by the loss's own optimum, not by a training fault.**
  - Under `path_direction` a side costs w(k) and flat costs the fixed `flat_cost` 0.25.
  - On the artifact, the unconditional mean penalty of a long is 0.407 and of a short 0.413.
  - A side beats flat only on rows where the model's conditional mean penalty is below 0.25. That needs the share of
    rows right at bar 1 by more than the round trip to rise from 0.45 to well above 0.6.
  - Even a selection that knew the realised move needs its top half to get 0.06. A score with rank IC 0.04-0.07
    cannot reach 0.25 on any row it can tell apart.
  - The `payoff` term cannot pull the other way, because it is in return units. A long's expected payoff is -0.0013
    per row, about 100 times smaller than the path penalties.
  - So "flat" is the Bayes answer to the loss as configured. This is the timidity the owner asked to remove, built
    into the default `flat_cost`. The defaults were chosen in this session (D-056).
- **High / low collapse because the towers can only read h, and h is shaped by close difficulty alone.**
  - Difficulty keeps the volatility (rank 0.43 on the excursion).
  - It does not keep the coin's last-bar position: the high / low labels are measured from the own last high / low.
  - R6's trunk receives the high / low mean gradients and keeps it.
  - This cause is named from the label definition and the difficulty head's ranks, not yet tested directly: see H14.

## Next hypotheses
- **H13 (decision scale):** make flat the "no edge" point.
  - Option 1: set `path_direction.flat_cost` to the TRAIN rows' mean penalty of the better side (about 0.41 here),
    fitted on TRAIN only.
  - Option 2: express the path penalty in return units (w(k) x the TRAIN mean |r1|, about 0.0134) so `payoff` and
    `path_direction` share one scale, with flat costing the payoff's flat cost.
  - Read: flat share < 0.9 and the net day mean above always_long on both seeds (the round 3 rule). Refuted if the
    head is still >= 0.9 flat.
  - Check the scale on TRAIN rows before the run: a calibrated flat_cost must give a non-flat optimum on a known
    signal.
- **H14 (what h keeps):** a linear probe from the frozen h of R5 and of R6 to the high / low labels on TRAIN, read on
  VAL.
  - If R5's probe is far below R6's, the trunk objective is the bottleneck.
  - The test arm then gives the towers a second, detached input (the stem output, or the last-bar features) or adds
    the high / low difficulty to the trunk objective. Either still keeps the trunk free of branch gradients.
  - Refuted if the two probes are equal: the towers, not h, are then the limit.
- **H15:** after H14, read the close again. If close comes back to R6's level when the towers read the stem output,
  the 0.028 loss was the same cause.
- The 7-fold walk-forward stays the test that decides. One fold is one market period.
