# Competitive experts, round 6: continuing the GRU arms from 30 to 50 epochs does not lift the close rank IC, and the experts stay below the no-expert model (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 6" (before the numbers). The 30-epoch GRU runs of `competitive-experts-004.md` were
resumed from their checkpoints (weights, optimizer state, epoch counter; epochs 31-50 only), same code commit c7a9834, fold 0,
seeds 0 / 1, lr 5e-5, d_model 128. Raw: Drive `ce1-gru_{a0,c4nb}_e50/out`.

| | GRU A0, 30 -> 50 epochs | GRU C4NB, 30 -> 50 epochs |
|---|---|---|
| TEST close rank IC, seed 0 / 1 | 0.0595 / 0.0667 -> 0.0580 / 0.0654 | 0.0476 / 0.0081 -> 0.0480 / 0.0195 |
| best epoch (of 50) | 30 / 29 -> 49 / 50 | 30 / 30 -> 46 / 34 |
| close 80 % coverage | 0.86 / 0.85 -> 0.855 / 0.839 | 0.28 / 0.28 -> 0.267 / 0.262 |
| std of the close mean | 0.16 / 0.16 -> 0.19 / 0.19 | 0.62 / 0.76 -> 0.65 / 0.74 |
| close book net a trade (always up -0.133 %) | -0.141 / -0.118 -> -0.161 / -0.136 % | -0.152 / -0.165 -> -0.137 / -0.154 % |
| router load (test rows) | - | seed 0: 0.71 / 0.02 / 0.25 / 0.02; seed 1: 0.04 / 0.68 / 0.01 / 0.27 |

Question 1 (does GRU A0 keep rising: best epoch > 40 and close IC above its 30-epoch value by more than 0.005): the best epoch
(chosen on validation) moved to 49-50 but the TEST close IC is 0.0015 / 0.0013 **lower**, and the book is lower: **no**, the
extra 20 epochs add validation fit, not test skill. Question 2 (C4NB against A0 at 50 epochs, the round-4 rule: A0 mean 0.0617, sd
0.0052, bound 0.0513): C4NB 0.0480 and 0.0195 are both below it: **does not hold**. The book is no clearer (seed 0 above A0's,
seed 1 below).

## What the model learned
Nothing new from the longer run: A0's close IC and coverage are where they were, the validation-selected epoch drifts
later; C4NB's IC rose a little on seed 1 (0.008 -> 0.020) and stays well under A0's, with the same collapse of coverage (0.26)
and a mean four times as dispersed. The router still serves one or two experts (0.71 + 0.25 on seed 0, 0.68 + 0.27 on seed 1).

## Where it is right and where it fails
By the aggregates only (as in round 4): the interval does not follow the dispersion; per-group readings of the same checkpoints
at 30 epochs are in `competitive-experts-007.md` (the 50-epoch checkpoints were not re-read there).

## The samples it failed on
Not read here (see `competitive-experts-007.md` for the 30-epoch pick-versus-winner reading).

## Bias
Share predicted up: A0 0.55 / 0.39, C4NB 0.27 / 0.72: the seed-dependent lean persists (it is in A0 too).

## Selective use
Not tried (coverage 0.26).

## Why it failed
The round-5 cause stands and training length does not change it: the pick does not follow the winner (`-007`), so more
epochs refine what the router already cannot place.

## Next hypotheses
As in `-003` / `-007`: H12 with an observable regime proxy, H14, H10. Longer training is closed for this recipe.

## Not verified
One fold, two seeds; the best-epoch drift to 49-50 may continue (not run past 50); no diagnostics on the 50-epoch checkpoints.
