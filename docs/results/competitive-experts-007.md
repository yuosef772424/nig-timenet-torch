# Competitive experts, round 8: the tests of the E5 models applied to the real-data models: the router agrees with the winning expert only at chance and the experts' validation loss is far above their training loss (a look, rule C5)

Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md`, "Round 8" (before the numbers). Script
`real_e5_tests.py` (commit of this note's branch head), raw `real/results_e5tests.jsonl`. Models: the finished 30-epoch fold-0
runs, seeds 0 / 1: transformer `big_a0`, `big_c4nb` (round 4b) and GRU `gru_a0`, `gru_c4nb` (round 5), re-opened from their
checkpoints (no training, best-epoch weights; code commits 9a8bb05 / c7a9834). What E5 reads that can be formed on real data
is applied; the E5 oracle ratio cannot (no planted regime), so two **ex-post proxy regimes** stand in for it, known only after
the fact like the oracle id and never a model input: market direction (sign of the cross-sectional mean realised close return
at the timestamp, 2 groups; group 0 = down) and cross-sectional dispersion (tercile of its std).

| TEST, seed 0 / 1 | transformer A0 | transformer C4NB | GRU A0 | GRU C4NB |
|---|---|---|---|---|
| close NLL (the model's own output) | 1.74 / 1.73 | 3.34 / 3.40 | 1.73 / 1.73 | 3.69 / 3.55 |
| train / val loss at the best epoch | 8.80 / 7.65 (seed 0) | 7.07 / 10.18 | 8.84 / 7.59 | 7.17 / 10.36 |
| router pick = winner (chance with the same shares) | - | 0.335 (0.331) / 0.332 (0.326) | - | 0.307 (0.304) / 0.324 (0.324) |
| experts used by the router (pick share) | - | 2 of 4 (0.58 + 0.41 / 0.47 + 0.50) | - | 1-2 of 4 (0.69 + 0.28 / 0.67 + 0.27) |
| share of rows each expert wins (labels used) | - | 0.16-0.34 each | - | 0.16-0.35 each |
| MI pick vs market direction / dispersion (nats) | - | 0.000-0.002 / 0.003-0.010 | - | 0.002-0.006 / 0.010-0.014 |
| MI winner vs market direction / dispersion | - | 0.23 / 0.05 | - | 0.23 / 0.05 |
| model rank IC, market-down bars / up bars | 0.14 / 0.00, 0.20 / -0.05 | 0.15 / -0.06, 0.06 / -0.01 | 0.19 / -0.05, 0.21 / -0.05 | 0.19 / -0.07, -0.10 / +0.10 |
| model rank IC by dispersion tercile (low / mid / high) | 0.04 / 0.09 / 0.05 (s0) | 0.02 / 0.07 / 0.02 (s0) | 0.05 / 0.09 / 0.04 (s0) | 0.06 / 0.07 / 0.02 (s0) |

## What the model learned
The tests read the same thing on both trunks. The router does not predict which expert wins a row: its pick equals the
winner on a third of the rows, which is what a router with the same pick shares would get by chance (0.30-0.33), on
val as on test. Every expert wins rows (0.16-0.35 of the test rows each), but the router sends nearly everything to
one or two. The pick carries no information about either proxy regime (MI <= 0.014 nats, rule of the pre-registration:
specialising needs > 0.05 on both seeds: **not met**). The winner's MI with market direction (0.23) is **not** evidence
of specialisation: the winner is chosen with the label and the direction is made from the labels, so it is tautological;
only the pick's MI is a test of the model.

## Where it is right and where it fails
By group, ex-post: every arm, experts or not, has a positive close rank IC on market-down bars (0.06-0.21) and about zero or
negative on up bars, and its best dispersion tercile is the middle one; this is the same pattern in A0, so it is not the
experts' (a group made from the realised outcome biases the reading: only the common pattern, not a level, is taken from
it). The experts are lower than A0 in the middle and high terciles; GRU C4NB seed 1 flips the sign of both direction
groups (-0.10 / +0.10), the seed that has pooled IC 0.008.

## The samples it failed on
The rows where the pick is not the winner (two thirds of them): the winner is the expert with the lowest NIG NLL of the row
and the per-expert test NLLs are 3.2-3.8 against the A0's 1.73, so a row won by an expert the router did not pick is on
average read by an expert that is about 2 nats worse than the model without experts. Per coin and per day not read.

## Bias
Share predicted up (test): A0 0.44 / 0.37 (transformer), 0.37 / 0.72 (GRU); C4NB 0.42 / 0.49, 0.29 / 0.71: the swing across
seeds in the GRU arms is in A0 as well, so it is not specific to the experts.

## Selective use
Not tried: the experts' interval covers 0.28-0.30.

## Why it failed
The E5 tests on real data give the same two signatures as E5 round 1: (1) the router's agreement with the winner is at
chance, so the second loss term (cross entropy on the winner) is not learned beyond the base rate; (2) the train loss is
the min over the four experts (it is flattered by the choice) while the validation loss is the router's pick, hence
7.1-7.2 against 10.2-10.4 (A0 has validation below train by 1.1-1.2, from the data, not from a pick). On E5 the gap was
about 4 nats against 0.9. Note the gap includes this structural part, so it is evidence of the pick failing rather than
of overfitting alone.

## Next hypotheses
- H14 (calibration) and H10 / H12 as in `competitive-experts-003.md`, now with a measurable aim from this round: raise the
  pick-winner agreement above chance (H12: winners given by an observable regime proxy known at prediction time, e.g.
  trailing market volatility or sign, then the router has something to learn).
- A trailing, observable regime proxy (not ex-post) should replace the proxies of this round if a regime test of the
  router is wanted.

## Not verified
One fold, two seeds; ex-post proxies, not an oracle (the E5 ratio is not formed); no per-coin map; the 50-epoch runs and the
E5 runs of the same recipes (round 7) are read in their own notes.
