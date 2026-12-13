# Competitive experts, round 3: at the earlier model size and 30 epochs the four experts without balancing still trail the no-expert model on the real 4 h panel (a look, rule C5)

Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md`, "Round 4" and "Round 4b" (before the
numbers). Commit b6cd646 (config commit; runs from the branch head at the time). Colab T4, two parallel processes. Raw:
`real/results_big_e30.md`. Fold 0 of the expanding walk-forward of `mx-real-4h-001.md` (TEST 2023-01-06 .. 2023-07-05),
seeds 0 / 1, 100000 rows, d_model 128, 4 layers, 8 heads, towers 64, experts 64, lr 5e-5, `rank_ic` term, `relative`,
`heads.ordered_means false`, 30 epochs with patience 30, best-epoch weights restored. Only fold 0 (timing: 7 folds would
be hours). Follows `competitive-experts-002.md`.

| | A0 `big_a0` | C4NB `big_c4nb` (`comp4_nobal`) |
|---|---|---|
| TEST close rank IC, seed 0 / 1 | 0.0629 / 0.0645 | 0.0384 / 0.0252 |
| best epoch (of 30) | 19 / 19 | 24 / 20 |
| high / low rank IC | 0.486 / 0.536 | 0.498 / 0.539 (seed 0), 0.493 / 0.536 |
| close 80 % interval coverage | 0.86 / 0.84 | 0.30 / 0.29 |
| std of the close mean | 0.19 / 0.21 | 0.67 / 0.65 |
| close book net a trade (always up -0.133 %) | -0.152 % / -0.154 % | -0.194 % / -0.169 % |

Pre-registered rule: C4NB "holds" if its close rank IC is >= A0's minus twice A0's seed spread (0.0016) on both seeds and
its net book is not below A0's: **fails on both** (0.025 and 0.038 below; books 0.04 / 0.015 lower). It does not "help".
The size and the 30 epochs closed part of the gap of round 3 (close IC -0.019 -> +0.032 on average; A0 0.051 -> 0.064)
but A0 gained as much, and the best epochs are 19-24 of 30, so epochs beyond about 25 add nothing.

## What the model learned
The volatility ranking: high / low rank IC 0.49-0.50 / 0.54 with experts, equal to or a little above A0's (0.486 / 0.536),
the one place the experts do not lose. The close mean has a rank IC above zero on both seeds (0.025-0.038, A0 0.063-
0.065, shuffled 0) so the experts read part of the signal the no-expert model reads; but its mean is dispersed three
times more (std 0.65-0.67 against 0.19-0.21).

## Where it is right and where it fails
By the aggregates: the close interval covers 0.29 where it should cover 0.8 (A0 0.84-0.86), so the uncertainty does not
follow the dispersion of the mean; the close book is worse than A0's on both seeds. Not mapped per coin group or regime
(the tables hold no router pick), so where in the market the experts are right was not read.

## The samples it failed on
Not read: no per-row pick or per-expert mean was saved; the next run needs them in the test table.

## Bias
Share predicted up 0.42 / 0.49 against 0.51 realised (A0 0.44 / 0.37): no larger lean than A0's. The loss is the
dispersion of the mean, not its sign.

## Selective use
Not tried. With coverage 0.29 the sd cannot rank the rows by reliability, so a rule on it has nothing to select.

## Why it failed
The same cause as rounds 1-2: the winner is the expert that fits the row best (the loss is the min over the experts), not
the expert of a market state, so each expert carries its own rows and the mean at test time is the pick of a router
that cannot predict them. The router also collapses: without balancing two experts take 98-99 % of the TEST rows
(0.58 / 0.41 and 0.47 / 0.50), the other two are dead, as at the small size. Evidence added here: coverage 0.29 and the
three-fold dispersion of the mean, at a size and an epoch budget where A0 is well calibrated.

## Next hypotheses
- H10 (soft competition first, annealed): the direct test of the symmetry argument; refuted if the winner-regime MI on E5
  stays < 0.05 at the last epoch on both seeds (run it on E5 first, minutes).
- H12 (winners given): the true regime as the assignment on E5 (`fixed_regime`-like): separates "experts cannot learn the
  flip" from "competition cannot find it".
- H14 (calibration): the experts' dispersion is not matched by the uncertainty tower, which reads the winner's `h.moe`
  only; train the sd on the pooled mean of the experts, or on the router-picked expert only, and check coverage
  reaches 0.8 with the rank IC unchanged. Refuted if the coverage stays < 0.6.
- Kept (off by default): everything of rounds 1-2 (router `competitive`, `competitive_abs`, presets, trainer hook).

## Not verified
One fold of seven, two seeds, one lr; the near-equal 0.19 against 0.21 std of A0's mean was not compared with the 3e-4
reference at this size; per-row router behaviour on real data; the train-val gap per epoch (the history is in the
checkpoints, not read).
