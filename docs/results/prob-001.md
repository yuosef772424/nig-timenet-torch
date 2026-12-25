# PROB: the probability of beating the median coin is true and earns little; the position bias adds nothing; no arm goes on

Pre-registration: `docs/audit/2026-12-25-prob/PREREGISTERED.md`. Tables: `reading.txt`, `probabilities.txt`, `why.txt`, `trim.txt` there. Read once on 2026-12-25 01:07 UTC, all 320 quarters there.

Status: ENDED WITHOUT A FINALIST, by the registered rule (net above `many` and above MASTER on both halves: none of the five). Stage B was not run.
- Position bias: **NO GAIN SHOWN** (-0.002 a day against its control, CI95 [-0.013, 0.007]; under 0 on both halves).
- Probabilities: **TRUE for `many_prob`** (P of beating the day's median coin). Not for `many_up` (calibration error 0.052 on 2024-26) and not for `many_prob_pos` (Brier skill -0.002 on 2022-24).

## The numbers
Net in % a day of capital, mean of seeds 0 to 3 (MASTER 2 to 5), 0.08 % a side and funding charged.

| | MASTER | `many` | `many_prob` | `many_up` | `many_att` | `many_pos` | `many_prob_pos` |
|---|---|---|---|---|---|---|---|
| net, 2022-24 | 0.041 | **0.075** | 0.033 | 0.022 | 0.053 | 0.050 | 0.047 |
| net, 2024-26 | **0.064** | 0.046 | -0.009 | -0.009 | 0.061 | 0.059 | 0.010 |
| net, four years | 0.053 | **0.061** | 0.012 | 0.007 | 0.057 | 0.055 | 0.029 |
| max DD | 12.3 % | 15.8 % | 31.5 % | 25.7 % | 10.6 to 11.0 % | 10.0 % | 21.7 % |
| rank IC, four years | 0.063 | 0.071 | **0.091** | 0.082 | 0.071 | 0.072 | 0.088 |
| jump part, 2024-26 | -0.014 | -0.037 | -0.069 | -0.067 | -0.034 | -0.033 | -0.061 |
| correlation with volatility | -0.23 | -0.32 | -0.48 | -0.47 | -0.31 | -0.31 | -0.45 |
| without the 5 % / 5 % extreme trades | 0.056 | 0.061 | 0.045 | 0.049 | 0.055 | 0.055 | 0.048 |

`many_prob` less `many`: -0.049 over four years, CI95 [-0.072, -0.026]. `many_up` less `many`: -0.054 [-0.085, -0.020].

| probability | skill, 2022-24 / 2024-26 | calibration error | hit rate | AUC in a day |
|---|---|---|---|---|
| `many_prob` | 0.004 / 0.009 | 0.012 / 0.007 | 52.9 % / 53.8 % | 0.540 / 0.552 |
| `many_up` | 0.008 / 0.010 | 0.016 / 0.052 | 53.4 % / 56.0 % | 0.535 / 0.521 |
| `many_prob_pos` | -0.002 / 0.008 | 0.032 / 0.013 | 52.6 % / 53.8 % | 0.538 / 0.551 |

## What the model learned
- `many_prob` gives true probabilities on days it did not see: on 2024-26, of the coins it gave 0.60 to 0.65, 60.6 % beat the median; of those it gave 0.35 to 0.40, 39.5 %. They are narrow: most lie between 0.40 and 0.60.
- It does not fall back to a base rate as the old direction head did (`docs/results/dir-001.md`); it orders the coins of a day better than any net so far (rank IC 0.091).
- `many_up` leans up: on 2024-26 it said 48.9 % on average and 44.0 % rose. The level of the market changes between the training and the test years, and the net keeps the old one.

## Where it is right and where it fails
Right more often, and poorer: the highest rank IC and AUC go with the lowest net. Both probability arms lose on 2024-26, where the coins jump.

## The samples it failed on
Not read coin by coin. The jump part (-0.069 a day on 2024-26 against -0.037 for `many`) names the kind: coins sold that then jumped. Without the extreme trades `many_prob` still earns 0.045 a day.

## Bias
The probability arms lean against volatility half as much again as `many` (-0.48 against -0.32). A volatile coin is usually under the median and at times far above it: P(beat the median) is truly low, and selling it is a bad trade.

## Selective use
By size of probability only, in `probabilities.txt`. No rule was chosen from it.

## Why it failed
**The question leaves out the size of the move.** Cross entropy on the side counts a fall of 1 % and a jump of 200 % alike; the book does not. MASTER's squared error on the scaled move keeps the size.

For the position bias: the 158 features already look back 60 days, so there is little left in the eight days for attention to find. `many_att` and `many_pos` are the same book (correlation 0.96), and neither is off `many`.
The old records do not show a gain either (`docs/results/rw-001.md`: -0.0043 rank IC).

## Next hypotheses
1. **MANYTAIL**: three probabilities, of a large rise, a large fall and neither, with the size measured in the day's own spread; the score is the first less the second. It gives the owner a rise and a fall that do not add up to
   one, and it sees a coin that may jump either way. Refuted if its net is not above `many`'s on both halves, or its jump part is not nearer 0.
2. **PROBSHOW**: trade `many` or MASTER as they are and print `many_prob` beside each trade as information. Nothing to prove but its calibration on new days.

Both halves have been read many times; whatever wins there needs new days.
