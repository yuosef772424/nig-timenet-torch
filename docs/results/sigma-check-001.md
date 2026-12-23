# SIGMACHECK: the model's sigma is real volatility clustering, not a leak, but a plain NATR forecasts the next move's size better (0.39 vs 0.27); the calm-beats-wild tilt is the classic low-volatility anomaly, as strong with NATR; no sigma-based book pays after cost (a look, rule C5)

Pre-registration `docs/audit/2026-12-18-sigma/PREREGISTERED.md`, written before any number. Script `sigma_check.py`;
raw `docs/audit/2026-12-18-sigma/sigma_check.json`. Signals: the seed mean (5 seeds; 3 for C fold 0) of this
project's relative model (`flipdecomp-001` P for sigma, C = XSCENTER for mu), TEST of folds 0-2 (24,081 rows a fold,
1,047 times of 4 h). Traditional predictors are past-only, from each coin's own bars.

## Results

Within-time rank IC with the NEXT bar's abs return (and range), per fold 0 / 1 / 2:

| predictor | next abs return | next range |
|---|---|---|
| model sigma | 0.241 / 0.285 / 0.289 | 0.449 / 0.541 / 0.533 |
| last bar abs return | 0.209 / 0.203 / 0.211 | 0.372 / 0.374 / 0.361 |
| last bar range | 0.350 / 0.348 / 0.355 | 0.648 / 0.647 / 0.649 |
| mean abs return, 24 bars | 0.377 / 0.368 / 0.373 | 0.699 / 0.691 / 0.696 |
| sd of 24 returns | 0.364 / 0.358 / 0.363 | 0.686 / 0.673 / 0.682 |
| NATR_14 | 0.392 / 0.385 / 0.389 | 0.732 / 0.729 / 0.731 |
| HAR (mean rank of 1/6/24-bar) | 0.358 / 0.351 / 0.355 | 0.660 / 0.655 / 0.650 |

- sigma explained by the traditional predictors (within-time rank R^2): 0.39 / 0.51 / 0.48. Its residual still ranks
  the next abs return at +0.055 / +0.046 / +0.059 and the range at +0.10 (partial IC).
- Leak check: IC(sigma, LAST bar's abs return) = 0.42 / 0.41 / 0.40, above its IC with the next one (0.24-0.29), and
  every past-only predictor beats sigma on the future: sigma follows the past (clustering), it sees no future.
- Calm beats wild (rank IC of minus the predictor with the next return): sigma +0.038 / +0.014 / +0.047; NATR +0.048 /
  +0.018 / +0.051; sd24 and HAR the same as NATR. mu (C) +0.039 / +0.030 / +0.043.

Books per time, net of 4 sides at 0.08 % (mean a rebalance; h = holding in bars, non-overlapping):
- h = 1: every book loses 0.29-0.41 % a rebalance (the cost is larger than a 4 h spread).
- h = 6: every book loses (-0.08 .. -0.85 %).
- h = 24 (the pre-registered hold): mu equal -0.03 / -2.19 / -0.10 %; mu 1/sigma -0.20 / -2.45 / -0.00 %; mu 1/NATR
  +0.16 / -2.51 / -0.11 %; low-vol by sigma -1.62 / -1.99 / +0.17 %; low-vol by NATR -0.95 / -2.09 / +0.40 %.

Against the rules: H1 PARTLY: sigma is matched AND beaten by traditional predictors (NATR +0.10 to +0.15 above it),
yet its partial IC beyond them is >= 0.02 on every fold (it carries a little extra). H2: no leak. H3: FAIL: 1/sigma
sizing does not raise the book's Sharpe on every fold (worse on folds 0 and 1 at h = 1 and h = 24) nor beat 1/NATR;
the low-vol book is negative on folds 0 and 1 at h = 24.

## What the model learned
A volatility forecast from the recent bars (volatility clustering, a real and well-known market property), worse
than the plain NATR feature it is given as an input, plus a small part the traditional predictors do not hold
(partial +0.05). The NIG sigma is trained to fit the likelihood of the relative label, not to rank the next move's
size, and it mixes epistemic and aleatoric parts.

## Where it is right and where it fails
Right in ranking the next range (0.45-0.54) and abs move (0.24-0.29), in every fold; it fails as a better-than-NATR
forecast in every fold.

## The samples it failed on
Not read row by row (a ranking comparison).

## Bias
None to report (a scale quantity).

## Selective use
1/sigma sizing of the mu book: no consistent gain (folds 0, 1 worse; fold 2 slightly better at h = 24).

## Why it failed
It did not fail as a forecast: it is a genuine but second-rate volatility forecast. The calm-beats-wild tilt is the
classic low-volatility anomaly that NATR carries equally, so it is not a discovery of the model; and no book built
on it covers 4 sides of cost at 1-24 bars on these folds (fold 1, Jan-Jul 2023, loses in every book).

## Next hypotheses
- Use NATR (or HAR) for volatility, not sigma; if the model's sigma is wanted, train it to rank the next abs move
  (a volatility objective) and judge it against NATR (a combination could reach above 0.39: the partial +0.05).
- LOWVOL answered here for this data: the effect exists in rank (+0.02-0.05) but its quintile book does not pay
  after cost; a long-only calm tilt against an equal-weight market (2 sides) is the remaining cheap reading.
- The owner's TF sigma (0.29-0.32 / 0.54-0.59 on its longer horizon) is likely in the same place: below a
  traditional NATR / range forecast; it can be checked once its tables carry NATR.
