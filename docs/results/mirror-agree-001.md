# MIRRORAGREE: on this project's relative models the rows where the model and its mirror agree (up on the chart, down on the flipped chart) are more accurate in BOTH VAL and TEST (P: +1.4 / +1.3 points, 9 of 9 seeds; IC 0.048 / 0.039 against 0.019); the absolute model only on TEST (a look, rule C5)

Owner's idea (2026-12-17): measure how often a model says "up" for a chart and "down" for the same chart mirrored, and
whether those consistent rows are more accurate. Script `docs/audit/2026-12-17-flip/mirror_consistency.py` (written by
the helper agent, checked by the lead: it reproduces `results.jsonl`'s IC and `decomp.jsonl`'s mirror agreement);
summary `docs/audit/2026-12-17-flip/mirror_consistency_summary.csv` (one row per model x stage). Accuracy = sign(mu)
against the label's sign (relative label for R / RB / RC / P / D80 / T80, absolute for A). No pre-registered rule: a
reading; the number to confirm is named under "Next hypotheses".

## Results

Mean per family and stage (n = seeds or fold-seeds; d_acc = accuracy on consistent minus inconsistent rows, "pos" =
how many of the n are > 0; IC within time):

| model | stage | n | consistent share | acc consistent / inconsistent | d_acc (pos) | IC consistent / inconsistent |
|---|---|---|---|---|---|---|
| P (walk-forward, relative) | VAL | 9 | 0.54 | 0.517 / 0.503 | +0.014 (9) | 0.048 / 0.019 |
| P | TEST | 9 | 0.53 | 0.514 / 0.501 | +0.013 (9) | 0.039 / 0.019 |
| D80 (mirror-split) | VAL | 9 | 0.37 | 0.520 / 0.499 | +0.022 (8) | 0.053 / 0.013 |
| D80 | TEST | 9 | 0.37 | 0.518 / 0.497 | +0.021 (8) | 0.040 / 0.010 |
| T80 (mirror-split, own even net) | VAL | 9 | 0.29 | 0.519 / 0.493 | +0.025 (7) | 0.044 / 0.015 |
| T80 | TEST | 9 | 0.30 | 0.513 / 0.495 | +0.018 (7) | 0.037 / 0.012 |
| R (single split, relative) | VAL | 3 | 0.53 | 0.523 / 0.512 | +0.011 (3) | 0.060 / 0.049 |
| R | TEST | 3 | 0.50 | 0.520 / 0.505 | +0.015 (3) | 0.069 / 0.030 |
| RB / RC (loss variants) | VAL / TEST | 3 each | 0.46-0.53 | 0.520-0.523 / 0.504-0.512 | +0.010 .. +0.017 | 0.058-0.069 / 0.031-0.051 |
| A (single split, absolute) | VAL | 3 | 0.56 | 0.506 / 0.515 | -0.008 (0) | 0.058 / 0.045 |
| A | TEST | 3 | 0.53 | 0.529 / 0.509 | +0.019 (3) | 0.054 / 0.039 |

(`flip-real-004` repeats `flip-real-001` to the last digit: the single-split runs are deterministic.) The strength
split (accuracy by quintile of |mu - mu_mirror| / 2 among the consistent rows) is in the csv (`q_acc`).

## What the model learned
On the relative models the mirror is an honest second opinion: when the model's reading of a chart and of its mirror
agree in sign, its call is right more often and its ranking is twice as informative, in the period the model was
selected on (VAL) and in the unseen one (TEST), on every seed of P. On the absolute model the agreement does not help
on VAL (its sign is dominated by the market level, which the mirror flips).

## Where it is right and where it fails
Works for every relative family (P, D80, T80, R, RB, RC); fails for the absolute arm on VAL (0 of 3).

## The samples it failed on
Inconsistent rows: accuracy at the base rate (0.49-0.51), IC 0.01-0.02: on half of P's rows the model has almost no
direction knowledge, and the mirror tells which half.

## Bias
Not measured here (a filter on rows, not a level).

## Selective use
This IS a selective rule: keep the consistent rows (about half for P). Not yet read as a book after cost, and not yet
compared with the simplest competitor of the same size: the rows with the largest |mu| (a consistent row may simply be
a row with a strong odd part).

## Why it failed
It did not fail on the relative models. For the absolute model the sign of mu carries the market level, which the
mirror reverses, so agreement measures the level, not the coin.

## Next hypotheses
- MIRRORFILTER (confirm): on P's folds 0-2 x seeds 0-4 tables, compare the consistent half with the top half by |mu|
  and with their intersection, as the quintile long-short book per time after cost, VAL-chosen; adopt the mirror
  filter only if it beats the |mu| filter of the same size on VAL and TEST.
