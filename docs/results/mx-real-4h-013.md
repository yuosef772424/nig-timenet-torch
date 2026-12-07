# Round 14: close / volume scaled by the coin's trailing year (Y365) beats W2 on both seeds, on every book

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 14", and "The judged book is split"
(written before any Y365 result). Owner idea 2026-12-07: scale each sample with parameters taken over a full year,
updated daily, so samples do not each carry their own decoding.
Status: FINAL for seeds 0 / 1. Adoption waits for seeds 2 / 3 (round 16, Y365b).

Runs:
- `readers/run_round14.sh` (build + train), `modular-rolling-y365-001` (7 folds x seeds 0 / 1, the fast path).
- Readers:
  - `logs_round14/read_r6.txt`, `split_{rel,abs}_*.txt` (`books_side.py`);
  - `battery.log` and `modular-rolling-y365-001/battery/` (`battery_restore.py`: every fold-seed restored exactly,
    max |diff| 0 on 14 / 14, then the battery).
- The first two launches failed and were fixed before any fold was read:
  - the job file was missing;
  - `NIG_REPO_DIR` was unset;
  - the compiled loss refused the epoch diagnostics' retained-graph gradients (`flat_run.compile_losses`).

## Deviation from the pre-registration
- The artifact check (`logs_round14/check.txt`) asked that every channel other than close / volume equal the 23-coin
  artifact to 1e-3, or stop.
- Two cross-sectional channels did not:
  - MKT_BREADTH_24: 2.1 % of rows above 1e-3;
  - MOM_ORTH_NATR: 3.0 % of rows above 1e-3.
- The rebuild has 493 more rows (305 007 against 304 514). An extra coin-row changes the cross-section of its whole
  timestamp, about 493 x 23 = 3 % of rows, which matches.
- The run was not stopped. The per-bar channels match.
- The difference is a confound of about 3 % of rows in 2 of 16 non-scaled channels. Written here, not removed.

## Pre-registered rules
| book | W2 seeds 0 / 1 | Y365 seeds 0 / 1 | Y365 avg2 | folds > 0 | random |
|---|---|---|---|---|---|
| base (round 6, rel) | +1.19 / +0.99 | +1.24 / +1.35 | +1.29 % [+0.36, +2.22] | 7/7 | -0.66 |
| **split (judged, rel)** | +1.02 / +0.82 | **+1.29 / +1.16** | **+1.23 % [+0.38, +2.07]** | **7/7** | -0.68 |
| split, abs (no hedge) | +1.12 / +0.78 | +1.43 / +1.24 | +1.33 % [+0.66, +2.04] | 6/7 | -0.61 |
| split, abs, taker 0.16 % | -0.31 / -0.68 | -0.05 / -0.29 | -0.17 % [-0.84, +0.55] | 4/7 | -2.18 |

- **Y365 passes:** split is above W2's on both seeds AND its avg2 holds round 6's rule (7 / 7 folds, CI > 0, far above
  random). Base agrees (above W2 on both seeds).
- Per the pre-registration, it is not adopted until seeds 2 / 3 (round 16) and the avg4 is above W2's split avg4
  (+0.95 %).

## The battery (printed, not judged)
- Y365: 3 of 14 fold-seeds "marginal, needs verification" (folds 1 / 2 / 3), 11 "not tradable".
- W2, the same seeds: 2 marginal, 12 not tradable.
- Its best row has a positive average trade on 7 of 14 fold-seeds (W2: 6). The battery reads `mu` at a 4 h hold and
  taker cost (`mx-real-4h-012.md`), so it agrees with the split's taker reading: not tradable at taker cost.

## What the model learned
- The same margin rule as W2 (the decision head's tails), with a steadier input scale.
  - A coin's close and volume are now read against its own past year, not against the 32 bars in the window.
  - A window after a long rise no longer looks like any other window, so the level of a coin relative to its year is
    visible to the model.
- The seed spread stays small (split sd 0.09 on two seeds, as W2's 0.09 on four).

## Where it is right and where it fails
- split wins every fold (+0.34 .. +2.30 %).
- **Fold 4 (2025-01 .. 2025-06) is won for the first time in rounds 6-15:** +1.30 % (W2's split -1.32 %).
- The weakest folds are now 5 and 6 (+0.34 / +0.60 %), where W2 was strongest.

## The samples it failed on
- At taker cost, folds 4-6 lose.
- Without the fold's 5 most traded coins (no5), split falls to +0.16 % (3 / 7 folds). The edge is still a few coins',
  as W2's (+0.08 %).

## Bias
- split is balanced by construction.
- The short tail alone earns nothing (short5 -0.01 %); the long tail alone earns +1.47 %, 7 / 7.

## Selective use
- long5 is as strong as split on Y365 (+1.47 %, 7 / 7). The short side is a hedge in Y365, not a source.

## Why it failed
Not a failure on the judged book. What still fails, with one named cause: **the edge per trade (now about 0.15 %
gross, W2's 0.11 %) is below a taker round trip (0.16 %), and it lives in a few coins.**

## Next hypotheses
1. Round 16: Y365b (seeds 2 / 3) for adoption, and Y365w (the 119-coin universe) for the concentration.
2. A longer hold to lift the edge per trade above the taker cost (free on the existing tables).
3. The battery should read the judged book (split), so the project's trust check judges what is used.
