# LONGTRAIN: trained for 24 epochs without a choice by validation, our model earns as much as MASTER. UNDECIDED by the rule

Pre-registration: `docs/audit/2026-12-24-longtrain/PREREGISTERED.md`. Full tables: `reading.txt` there. Read once on 2026-12-24 02:14 UTC, all 48 quarters there. The only change from
OWNMSE: 24 epochs and the last weights, in the place of at most 8 and the epoch with the best validation IC.

Status: UNDECIDED by the registered rule. All nine rules pass and the paired net is above 0, but its interval holds 0, and the single seeds lie 0.036 apart where NEW BASE asked for
less than 0.030. No claim that it earns.

## The numbers
Net and jump part in % a day of capital, 10 % a side, 0.08 % a side and funding charged. CI90 for a net, CI95 for the change.

| | OWNMSE | **LONGTRAIN** | MASTER | LONGTRAIN less OWNMSE |
|---|---|---|---|---|
| net, four years | +0.031 | **+0.053** [0.024, 0.082] | +0.053 | +0.022 [-0.013, 0.056] |
| net, 2022-24 | +0.045 | +0.055 [0.022, 0.089] | +0.041 | +0.011 [-0.025, 0.045] |
| net, 2024-26 | +0.018 | +0.050 [0.003, 0.097] | +0.064 | +0.032 [-0.024, 0.092] |
| jump part, four years | -0.020 | +0.001 | -0.006 | +0.021 [0.008, 0.035] |

Sharpe 1.54, max DD 12.3 %, 13 of 16 quarters above 0, +0.034 at 0.15 % a side, +0.037 on the liquid half. Single seeds +0.025, +0.061, +0.046 (OWNMSE +0.031, +0.045, +0.015).

## What the model learned
A ranking that is weaker by the usual measure and pays more: rank IC 0.055 against 0.063. On the validation days the IC is best at epoch 7 and falls slowly after it, while the profit on
the test days rises. So the validation rank IC chose the wrong weights, and earlier rounds that chose by it may have been judged too low.

## Where it is right and where it fails
Both legs over the basket gained: long +0.047 (0.041 before), short +0.049 (0.033). It no longer stands against the coins that jump: their mean rank on 2024-26 is 0.49 (0.42 before).

## The samples it failed on
2025Q4 (-8.2 %; MASTER -10.3 %), 2022Q3 (-3.8 %; MASTER +7.4 %) and 2023Q2 (-3.0 %; MASTER +7.9 %). The worst coin costs 3.0 % of capital in four years.

## Bias
None named: beta +0.011, the top coin holds 6 % of the profit. Seed 0 is weak on 2024-26 (+0.017).

## Selective use
Not tried on the days. **Its profit is not MASTER's profit:** the daily correlation of the two is 0.46. Half of the capital in each gives the same net, +0.053 [0.029, 0.077], with Sharpe 1.78
in the place of 1.51 and 1.54, max DD 10.9 % and 15 of 16 quarters. This was looked at after the fact and has no rule.

## Why it failed
It missed one bar, the agreement of the seeds, and three seeds say little about it. The paired interval is wide because two different trainings were compared.

## Next hypotheses
- OWNPAPER: this model frozen as its own paper book, and the half-and-half book beside it, registered before their first day. New days are the only judge left.
- MORESEEDS: seeds 3, 4, 5 of the same arm, so that the paper book holds a mean of six. About 50 minutes on an L4.
- ICPICK: earlier refused arms that chose their epoch by the validation rank IC, read again without the choice. Only those whose answer still matters.
