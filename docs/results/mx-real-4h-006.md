# Round 7: neither J1 (the means train the trunk too) nor J2 (the payoff trains the trunk too) beats W1; O-9 (the trunk learns only from its own objective) stays

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, round 7 and the owner's delegated O-9 decision
(round 8 section), written before J1 / J2 ran.
Status: FINAL. 7 folds x seeds 0 / 1 per arm, finished 2026-12-07.

Runs:
- Commit a088048, Colab T4 (second account), artifact `preprocessing_output_1` + path labels K = 5.
- Jobs `docs/jobs/modular-rolling-j{1,2}-001.json`, W1 copies that differ only in `trunk_joins`:
  - J1: mean.high / low / close joined to the trunk, `towers.mean.trunk_grad` 1;
  - J2: decision joined, `towers.decision.trunk_grad` 1000.
- Outputs: `MyDrive/crypto/nig_timenet_runs/modular-rolling-j{1,2}-001/out`.
- Readings: `logs_round7/read_r6.txt` and `logs_round7/streak_r6.txt` (readers `read_r6.py`, `streak_r6.py`).

## Pre-registered rules
An arm is better than W1 if its pooled relative book is above W1's on both seeds and holds round 6's accept rule.

Pooled day P&L of the relative book, mean [90 % bootstrap], folds above 0:

| | seed 0 | seed 1 |
|---|---|---|
| W1 (control, round 6) | +0.86 % [-0.03, +1.72], 6/7 | -0.03 % [-0.91, +0.86], 5/7 |
| J1 | +0.61 % [-0.25, +1.42], 6/7 | +0.18 % [-0.70, +1.02], 5/7 |
| J2 | +0.33 % [-0.48, +1.13], 6/7 | +0.52 % [-0.27, +1.29], 6/7 |

- Neither arm is above W1 on both seeds (each is below on seed 0, above on seed 1), and neither holds round 6's rule (every
  interval reaches below 0).
- **O-9 decision (delegated by the owner): the rule stays.** The trunk learns only from its difficulty objective, and
  `trunk_joins` is not part of the base recipe. The base stays W2 (round 6).
- J1's close rank IC by timestamp (the extra reading asked for):
  - J1 +0.044 against W1 +0.036 (mean of 7 folds), higher in 6 of 7 folds, equal in one; below the +0.06 expected.
  - The pre-registered reading for "IC up, book not": the decision head does not use what the ranking puts in h. The
    cause is in the head or its loss, not in the trunk.

## What the model learned
- J1: a trunk that also learns the means ranks the close move a little better (IC +0.044), but that does not reach the
  decision head's book.
- J2: the trunk's difficulty changed. The top-risk placebo, which reads only the trunk's s, moves from +0.26 / +0.18 % a
  day in W1 to +0.60 / +0.40 % in J2. The payoff gradient reshaped what the trunk calls risky, and the decision
  book got worse.
- **The persistence reading repeats on new runs** (round 9's secondary rule, read here on rounds it was not found on):
  - Streak >= 1 beats new entries (streak 0) on all four arm-seeds: J1 +0.70 / +0.39 % a day against -0.10 / -0.22 %;
    J2 +0.22 / +0.64 % against +0.11 / -0.12 %.
  - New entries alone are about 0 or below in every arm-seed.

## Where it is right and where it fails
- Both arms are above 0 in 5-6 of 7 folds on each seed, like W1.
- Their absolute books hold no better: J2 seed 1 +1.19 % [+0.09, +2.29], every other interval reaches 0.

## The samples it failed on
Not read per sample: the arms do not change the base recipe, and their per-fold lines are in `logs_round7/read_r6.txt`.

## Bias
- Long share by fold:
  - J1 is like W1: 45-62 % long, and short-heavy in fold 4 (24 / 16 % long);
  - J2 leans long: 51-94 % on seed 0, 40-72 % on seed 1.
- The side split: long +0.18..+0.66 % a day; short -0.37..+0.23 %. The edge stays on the long side.

## Selective use
- no5 (without the fold's 5 most traded coins): J1 +0.33 / +0.20 %, J2 +0.19 / -0.06 %. The concentration is the same
  as W1's.
- Unit-size books are again at least as good as risk-sized ones (J1 +1.09 / +0.62 %, J2 +0.65 / +0.70 %).

## Why it failed
One named cause: **the decision head does not read more from a trunk that knows more.** J1's trunk ranks the move
better (IC up in 6 of 7 folds), and the book does not follow. J2's trunk is pulled by the payoff, which changes its
difficulty signal (the risk placebo moves), not the head's selection. The bottleneck is the head and its selection,
not the trunk's information.

## Next hypotheses
- Keep O-9.
- The head's selection is where the gain is. The persistence reading (streak >= 1) is the strongest selection signal
  seen so far, repeated on new runs; it is judged as written on rounds 8-10.
- The concentration test (round 10, a wider universe) is the next decision about trust.
