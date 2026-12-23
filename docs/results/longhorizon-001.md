# LONGHORIZON (folds 0-2): the relative model's rank IC rises with the horizon (1 bar ~0.03, 6 bars ~0.07, 24 bars ~0.08, up to 0.14), but the quintile spread does not pay 4 sides (H6: no fold above 32 bp; H24: one of three) and is negative on folds 0-1 despite a positive IC (a look, rule C5)

Pre-registration `docs/audit/2026-12-18-longhorizon/PREREGISTERED.md` (H6, + H24), written before any number. The
XSCENTER relative model (`bc-wf-src-001` settings) trained and read on a 6-bar / 24-bar label (artifacts made by
`make_horizon.py` from `/content/art1`: 304,324 / 303,640 rows, labels re-encoded so `check_decode` passes, purge by
the K-bar label end), `flip_decomp.py` arm P, folds 0-2 x seeds 0-2. Read from each `decomp.jsonl` (`ls_gross` = the
mean over TEST times of the top-minus-bottom mu quintile K-bar return, gross).

## Results

Seed means per fold (IC within time; quintile gross in bp a K-bar hold; the cost of a long-short hold is 32 bp):

| arm | fold 0 | fold 1 | fold 2 |
|---|---|---|---|
| 1-bar model (balance-collapse-004, C), IC | 0.037 | 0.023 | 0.036 |
| H6 IC | 0.057 | 0.046 | 0.093 |
| H6 gross | -10.6 | -4.7 | +21.3 |
| baseline: 1-bar model held 6 bars (sigma-check-001) | -7 | -8 | +23 |
| H24 IC | 0.082 | 0.019 | 0.137 |
| H24 gross | -37.4 | -125.3 | +137.8 |
| baseline: 1-bar model held 24 bars | +29 | -187 | +22 |

Per fold-seed (IC, gross bp): H6 0/0 0.057 -6.7, 0/1 0.057 -9.7, 0/2 0.058 -15.3, 1/0 0.055 +10.4, 1/1 0.050 -20.5,
1/2 0.033 -4.0, 2/0 0.086 +29.6, 2/1 0.106 +24.3, 2/2 0.086 +10.1; H24 0/0 0.086 -53.7, 0/1 0.100 -1.2, 0/2 0.062
-57.2, 1/0 0.030 -138.2, 1/1 0.026 -100.4, 1/2 0.001 -137.2, 2/0 0.134 +158.4, 2/1 0.156 +162.7, 2/2 0.121 +92.3.

Against the rules: H6 FAILS (no fold above 32 bp; above the 1-bar baseline on fold 1 only); H24 FAILS (above 32 bp on
fold 2 only, mean over folds -8 bp; above the baseline on folds 1 and 2, not fold 0).

## What the model learned
A ranking that gets stronger with the horizon: the within-time IC doubles from 1 to 6 bars and reaches 0.08-0.14 at
24 bars on two folds. The coin's relative move over a day or four is more predictable than over 4 hours.

## Where it is right and where it fails
Fold 2 (2023-07 .. 2024-01 test) pays at both horizons (H24 +138 bp a 4-day hold, above the 32 bp cost on every
seed). Fold 1 (2023-01 .. 2023-07) fails badly at 24 bars (IC 0.02, -125 bp). Fold 0 has a good IC (0.06 / 0.08) but a
negative spread.

## The samples it failed on
Folds 0 and 1: a positive rank IC with a negative mean spread means the extreme quintiles' MEAN returns go against the
ranking while most coins rank right: a few large moves in the extremes (fat tails, likely the most volatile coins)
dominate the mean. Not yet read row by row: `quintile_profile.py` (post-hoc, not pre-registered: per-quintile mean /
median return, NATR, and equal / 1-NATR / rank-weighted books) was launched when runtime B was lost.

## Bias
Lean 0 by construction (xs_center).

## Selective use
Not read; the post-hoc profile above is the next reading (it decides whether a tail-robust book, rank-weighted or
1/NATR-weighted, turns the IC into a spread).

## Why it failed
Named cause, to be confirmed by the profile: the mean spread of equal-weight extreme quintiles is dominated by the
tails of the most volatile coins, which the rank IC ignores; plus a strong regime dependence (fold 2 pays, fold 1
loses at 24 bars).

## Next hypotheses
- Read `quintile_profile.py` (post-hoc) on H6 / H24; if a rank-weighted or 1/NATR book turns the IC into a spread on
  folds 0-2, pre-register it and test on folds 3-6 (H6 / H24 folds 3-6 were launched; check whether they ran).
- The horizon is the lever: the IC grows with it. A 24-bar model with a tail-robust book is the strongest candidate
  so far for paying the cost.
