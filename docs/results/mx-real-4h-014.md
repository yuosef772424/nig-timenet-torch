# Round 16a: Y365 is adopted (four seeds: split +1.23 % a day, 7 / 7 folds, seed sd 0.06)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 16" (written after Y365 seeds 0 / 1 were
read, before Y365b ran).
Status: FINAL for Y365b. Y365w (the 119-coin universe) is still running; it is written in its own note.

Runs:
- `readers/run_round16.sh`; `modular-rolling-y365b-001` (Y365, seeds 2 / 3, 7 folds, 20:12-20:53 UTC on the T4).
- Readers:
  - `logs_round16/split_y365x4_{rel,abs}_*.txt` (`books_side.py` on Y365 seeds 0 / 1 + Y365b seeds 2 / 3);
  - `y365b_battery.log` (`battery_restore.py`: every fold-seed restored exactly, max |diff| 0).

## Pre-registered rules
Four seeds side by side (avg4), pooled day P&L, mean [90 % CI]:

| book | W2 (round 15) | Y365 | folds > 0 | seeds 0 / 1 / 2 / 3 | sd |
|---|---|---|---|---|---|
| **split (judged, rel 0.04 %)** | +0.95 % [+0.26, +1.67] | **+1.23 % [+0.46, +2.03]** | **7/7** | +1.29 +1.16 +1.28 +1.20 | **0.06** |
| split random | -0.62 | -0.44 | 1/7 | | |
| base (round 6) | +0.78 % [+0.004, +1.54] | +1.02 % [+0.15, +1.88] | 6/7 | +1.24 +1.35 +0.88 +0.60 | 0.34 |

- **Y365 is adopted:** its four-seed split book holds round 6's rule (7 / 7 folds, CI > 0, above random) and its avg4
  (+1.23 %) is above W2's (+0.95 %). Seeds 2 / 3 alone: +1.28 / +1.20 (W2's +0.97 / +0.98).
- From here, the base model is Y365: W2's recipe on the artifact with `scaling.anchor_days` 365.

## Printed, not judged
| reading | split avg4 | folds > 0 |
|---|---|---|
| abs (no hedge), 0.04 % | +1.30 % [+0.62, +2.00] | 6/7 |
| abs, taker 0.16 % | -0.13 % [-0.80, +0.58] | 4/7 |
| no5 (rel) | +0.21 % [-0.18, +0.62] | 5/7 |
| no5 (abs) | +0.41 % [-0.12, +0.95] | 5/7 |

- The battery on seeds 2 / 3: "not tradable" on the fold-seeds read so far (it reads `mu`, 4 h, taker).

## What the model learned
- The same as round 14: the decision margin's tails. The yearly scale makes them steadier across seeds: the four seeds'
  split books are within 0.13 % a day of each other (W2's within 0.20 %).
- The long tail is the source (long5 +1.29 %, 7 / 7); the short tail alone earns nothing (short5 -0.04 %). It is the
  hedge that makes split steady.

## Where it is right and where it fails
- Every fold above 0 on split (+0.63 .. +2.87 %). Fold 3 (2024-07 .. 2025-01) is the strongest, folds 5 / 4 the
  weakest (+0.63 / +0.79 %).
- Without a hedge, fold 4 (2025-01 .. 2025-06) loses (-1.09 %).

## The samples it failed on
- The trades outside each fold's five most traded coins: no5 keeps a sixth of the profit (+0.21 of +1.23 %), CI across
  0.
- Every trade at taker cost.

## Bias
- None by side (split is balanced). A coin bias remains: the profit is concentrated in a few coins per fold.

## Selective use
- The edge is in the top 2.5 % of each side; nothing wider was read for Y365.

## Why it failed
Not a failure on the judged rule. What is still missing for money, with one named cause: **the edge per trade
(about 0.15 % gross) is below a taker round trip and sits in a few coins.** Y365w (119 coins) is the test of the
second part.

## Next hypotheses
1. Y365w (running): the concentration on a wider universe.
2. A longer hold (10 / 20 bars) to raise the edge per trade above the taker cost, read free on Y365's tables.
3. The battery on the split book, so that the project's check judges what is used.
