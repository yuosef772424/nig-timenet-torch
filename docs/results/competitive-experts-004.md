# Competitive experts, round 4: with a GRU trunk instead of the transformer the four experts without balancing still trail the no-expert model on the real 4 h panel (a look, rule C5)

Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md`, "Round 5" (before the numbers). Commit
c7a9834 (the runs used the worktree at that commit). Colab T4, two parallel processes. Raw: `real/results_gru_e30.md`.
Same set as `competitive-experts-003.md` (fold 0, TEST 2023-01-06 .. 2023-07-05, seeds 0 / 1, 100000 rows, d_model 128,
4 layers, towers 64, experts 64, lr 5e-5, `rank_ic` term, `relative`, 30 epochs, patience 30) with one change: the preset
`gru` (`trunk.kind gru`) on both arms. The earlier rounds used the transformer trunk. Owner 2026-12-10: fold 0 only.

| | GRU A0 | GRU C4NB (`comp4_nobal`) |
|---|---|---|
| TEST close rank IC, seed 0 / 1 | 0.0595 / 0.0667 | 0.0476 / 0.0081 |
| best epoch (of 30) | 30 / 29 | 30 / 30 |
| close 80 % interval coverage | 0.86 / 0.85 | 0.28 / 0.28 |
| std of the close mean | 0.16 / 0.16 | 0.62 / 0.76 |
| share predicted up (realised 0.507) | 0.37 / 0.72 | 0.29 / 0.71 |
| close book net a trade (always up -0.133 %) | -0.141 % / -0.118 % | -0.152 % / -0.165 % |

Pre-registered question 1 (rule of round 4: C4NB "holds" if its close rank IC is >= A0's mean minus twice A0's seed sd
and its net book is not below): A0 mean 0.0631, sd 0.0051, bound 0.0529; C4NB 0.0476 and 0.0081 are both below, and its
books are below A0's on both seeds. **Does not hold.** Question 2: the GRU alone leaves the no-expert model where it was
(close IC 0.0631 against 0.0637 for the transformer's A0) with a smaller dispersion of the mean (0.16 against 0.19-0.21).
So the failure of the experts of round 3 is not the transformer's.

## What the model learned
A0 as before: the close mean has a rank IC about 0.06 and the volatility ranking is read (high / low rank IC 0.494 /
0.546). C4NB reads the volatility ranking a little less (0.485 / 0.528) and the close mean unevenly: 0.048 on seed 0,
0.008 (about nothing) on seed 1.

## Where it is right and where it fails
By the aggregates: the close interval covers 0.28 where it should cover 0.8 (A0 0.85-0.86), the same collapse as with the
transformer (0.29-0.30), and the mean is four times more dispersed than A0's. Not mapped per coin group or regime (the
tables hold no router pick).

## The samples it failed on
Not read: no per-row pick or per-expert mean is in the test table.

## Bias
Share predicted up is far from 0.507 on some seed for both arms (A0 0.37 / 0.72, C4NB 0.29 / 0.71): with the GRU the sign
lean changes with the seed in A0 too, so it is not specific to the experts. The book of A0 beats always-up on seed 1
only (-0.118 % against -0.133 %); no arm pays after cost.

## Selective use
Not tried: with coverage 0.28 the sd cannot rank the rows by reliability.

## Why it failed
The cause named in rounds 1-3 stands and is now independent of the trunk: the winner is the expert that fits the row
best, not the expert of a market state, so the experts carry rows and the mean at test time is the pick of a router that
cannot predict them. Evidence added: the same coverage collapse (0.28) and dispersion (3.9-4.7 times A0's) on a
different trunk. New: the seed-to-seed spread of C4NB's close IC is large (0.0476 against 0.0081), as a winner-take-all
assignment that is set early would give; not tested.

## Next hypotheses
- H14 (calibration): train the sd on the router-picked expert only or on the experts' pooled mean; refuted if coverage
  stays < 0.6 with the rank IC unchanged.
- H10 (soft competition, annealed) and H12 (winners given = the true regime) on E5, as in `competitive-experts-003.md`.
- Kept: the GRU runs have their best epoch at 29-30 of 30, so the budget is not what ends A0 here (the transformer
  peaked at 19-24); a longer run of GRU A0 would show if it keeps rising. Not run.

## Not verified
One fold of seven, two seeds, one lr; the router load and the per-expert behaviour on real data (not computed this round);
the seven-fold pooled view (the 7-fold jobs were stopped during fold 1 on the owner's instruction, nothing read);
whether more than 30 epochs changes the GRU arms.
