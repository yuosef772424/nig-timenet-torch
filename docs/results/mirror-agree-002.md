# MIRRORFILTER: the mirror-consistent rows are about as good as the same number of strongest-|mu| rows (accuracy 4 / 7 of 15, IC 7 / 6 of 15): the mirror filter adds no information of its own; their intersection is slightly the best (12 of 15); no 1-bar book pays (a look, rule C5)

Pre-registration `docs/audit/2026-12-18-mirrorfilter/PREREGISTERED.md` (+ amendment: zero labels left out of the
accuracy), written before the rule was read. Reader `mirror_filter.py`; raw `mirror_filter.json`; rows
`mirror_rows-001` (P = the plain relative model, folds 0-2 x seeds 0-4, VAL and TEST, the model's mu on each window and
on its mirror, produced by the helper agent's `mirror_consistency.py --rows`; alignment checked: IC 0.045 / 0.043 as
in the earlier summary).

## Results
Mean over the 15 fold-seeds (CONS = the model and its mirror disagree in sign, i.e. consistent; TOPMU = the same
number of rows with the largest |mu| in each timestamp; BOTH = both; counts = CONS > TOPMU, BOTH > TOPMU of 15):

| stage | measure | ALL | CONS | TOPMU | BOTH | CONS > TOPMU | BOTH > TOPMU |
|---|---|---|---|---|---|---|---|
| VAL | accuracy | 0.515 | 0.521 | 0.523 | 0.528 | 4 | 12 |
| VAL | IC | 0.041 | 0.048 | 0.046 | 0.049 | 7 | 8 |
| VAL | quintile gross, bp a bar | +2.0 | +2.1 | +2.0 | -0.1 | 9 | 8 |
| TEST | accuracy | 0.514 | 0.518 | 0.519 | 0.523 | 7 | 12 |
| TEST | IC | 0.033 | 0.039 | 0.037 | 0.040 | 6 | 7 |
| TEST | quintile gross, bp a bar | +0.1 | -0.4 | +1.4 | +0.9 | 5 | 8 |

Kept share: CONS = TOPMU 0.53-0.54, BOTH 0.30-0.31. Every book is about -30 bp a bar after 4 sides.

Against the rule: FAIL: CONS does not beat TOPMU on accuracy (4 and 7 of 15) and only marginally in mean IC (7 and 6
of 15).

## What the model learned
The consistent rows are better than all rows (accuracy 15 / 14 of 15) mostly because they are the rows where the
model's signal is strong: a strong odd part keeps its sign under the mirror. The mirror adds little beyond |mu|; the
small gain of the intersection (+0.4-0.5 points of accuracy over TOPMU on 12 of 15 in both periods) says the two
filters are not quite the same.

## Where it is right and where it fails
Both filters raise accuracy over all rows in both periods; neither makes a 1-bar book pay.

## The samples it failed on
The inconsistent rows (near the base rate), as in mirror-agree-001; they are also mostly the weak-|mu| rows.

## Bias
Not read (a row filter).

## Selective use
BOTH (31 % of rows): accuracy 0.528 / 0.523, the best of the four, too small an edge for a 1-bar book.

## Why it failed
The mirror consistency of a relative model is largely a function of the signal's strength, which |mu| already
measures; mirror-agree-001's comparison was against all rows, not against a filter of the same size.

## Next hypotheses
- Keep the intersection (consistent AND strong) as a selection rule to re-read on a longer-horizon model (the 1-bar
  horizon cannot pay 4 sides whatever the filter).
- The decisive step is the label horizon (6 or 24 bars), not the row filter.
