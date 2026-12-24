# H8TIMING: letting the 8 h forecast choose the hour of the daily trades adds nothing

Pre-registration: `docs/audit/2026-12-24-h8timing/PREREGISTERED.md`. Table: `reading.txt` there. Read once on 2026-12-24 02:45 UTC. Open coins, 2022-07 .. 2026-06.

Status: NOT WORTH IT, by the registered rule.

## The numbers
Net in % a day of capital, on the 8 h grid, 0.08 % a side and funding charged; CI95 of the paired difference.

| | all trades at 04:00 | timed | difference | placebos beaten |
|---|---|---|---|---|
| MASTER (decides) | +0.0498 | +0.0484 | **-0.0014** [-0.0064, 0.0039] | 16 of 40 |
| LONGTRAIN, three seeds | +0.0474 | +0.0468 | -0.0006 [-0.0062, 0.0053] | 31 of 40 |

About 42 % of the wanted trades waited.

## What the model learned
The 8 h forecast (a ridge) is real across all coins (`docs/results/h8-gate-001.md`), but not useful on the few coins the daily model wants to trade at that moment.

## Where it is right and where it fails
In the kind form, traded at the very moment of the forecast, it beats all of 10 placebos for both books and still only makes good the cost of waiting: +0.0001 for MASTER, +0.0035
[-0.0021, 0.0091] for LONGTRAIN. Four hours later nothing is left.

## The samples it failed on
2024-26 for MASTER (-0.0036), the years in which the 8 h forecast itself is weak. Single coins were not read.

## Bias
None seen: funding, cost and drawdown are the same as without timing.

## Selective use
Not tried: waiting only when the forecast is extreme would touch fewer trades, and the gain is bounded by the turnover, a quarter of the capital a day.

## Why it failed
Waiting has a price: the daily signal earns while the forecast waits (the placebos lose 0.0006 to 0.0034). The forecast's worth fades within hours, and the traded amount is small.

## Next hypotheses
- None on 4 h candles. The hour of the trade is worth at most a few thousandths of a per cent a day here: trading at the decision itself in the place of four hours later gives +0.003 to
  +0.005. That is a question for the execution of the paper book, not for a model.
