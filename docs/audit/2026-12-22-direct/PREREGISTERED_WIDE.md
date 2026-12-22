# Round DIRECTW (2026-12-22): the repaired model on the wide daily universe, and its depth

Owner 2026-12-22: a T4 "to try our own model" while the L4 trains the open-source ones; measure the depth that fits the task. Written before any
number of this round. Why wide and not the 23 coins: part 2 of Round DIRECT found nothing linear to read there, and its rule forbids larger models
on those inputs. An earlier wide round (`docs/results/mx-real-4h-020.md`, the old design, 4 h, 100 coins) failed; what differs here is the repaired
model, a 5-day hold judged from 60 days of history, and about 197 coins a day.

## Data, book, judge
Round XS1's, unchanged (`docs/audit/2026-12-22-xs1/PREREGISTERED.md`): universe, quarters, purge, beta-neutral 10 % book, 0.08 % a side, funding,
judged 2024-07-01 .. 2026-06-30, both holdouts closed. Input: 60 daily bars x 10 channels a coin (returns and ranges in the coin's own volatility,
turnover, trades, taker share, funding, two levels), `lab/direct/wide_direct.py`. The model is preset `direct` with the package's own losses and
trainer: learning rate 1e-4, 8 epochs, the epoch chosen by `val_rank_ic_close_path`.

## Step 1: known answers on this panel (one quarter, 2024Q3, seed 0 and 1)
The strength is about the rank IC a perfect model would reach. L (linear, turnover 12 days back) at 0.05; N (its sign times the last return; no
linear part) at 0.05, 0.10 and 0.20; depths 0, 1, 2, 4. It answers how strong a non-linear signal must be before a deeper tower reads it.
**If depth 1 recovers less than 0.40 of L, the runner is broken and step 2 does not start.**

## Step 2: real labels
Depths 0, 1, 2, 4 x seeds 0, 1, 2 x 8 quarters, and a ridge on the same inputs (its penalty by validation).
- **Depth, by validation only:** the smallest depth whose mean validation rank IC over quarters (seeds averaged) is within one standard error
  over quarters of the best. The test numbers of the other depths are information.
- **Accept rule for the chosen depth, each seed:** rules 1 to 5 of XS1, where the references are XS1's and this ridge. The judged span has already
  been read for eight signals in XS1, so a pass is a candidate for the two holdouts, not a result.
- **RIDGEGATE:** if the chosen depth does not beat this ridge's Sharpe on all three seeds, no larger network is trained on these inputs.

## The lead's expectation
L is read at 0.6 or more; N needs 0.10 or more and depth 1 is then enough. On real labels the validation curve is flat, depth 0 or 1 is chosen, the
test IC is 0.02 to 0.05, and the book fails on cost or on the squeezes of the short leg as LGB did; one chance in seven of a pass.

## Step 1, result (2026-12-22 20:25 UTC): rank correlation of the score with the planted signal, seeds 0 / 1
| depth | L 0.05 | N 0.05 | N 0.10 | N 0.20 |
|---|---|---|---|---|
| 0 | 0.568 / 0.595 | -0.004 / -0.012 | -0.001 / -0.009 | 0.007 / -0.004 |
| 1 | 0.598 / 0.594 | 0.028 / 0.017 | 0.038 / 0.027 | 0.066 / 0.174 |
| 2 | 0.557 / 0.590 | 0.034 / 0.077 | 0.163 / 0.145 | 0.376 / 0.347 |
| 4 | 0.578 / 0.577 | 0.033 / 0.016 | 0.179 / 0.024 | 0.388 / 0.353 |

- The ridge reads 0.606 of L. **The gate passes** (depth 1: 0.598 and 0.594), so step 2 started.
- **A product of two inputs needs two layers.** Depth 2 reads it from a strength of 0.10; depth 4 adds nothing at 0.20 and is less steady at 0.10; depth 1 is far
  behind, against the lead's expectation. At 0.05 no depth reads it from 117,787 rows, as on the 23 coins.
- Depth 2 loses at most 0.04 on the linear signal. The real-data depth is still chosen by the registered validation rule.
