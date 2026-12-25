# Round MEAN5 (2026-12-25, before any number of its trainings): `many` told to order the coins by the mean of the next five days

The owner's request of 2026-12-25: a small test in which the target is the order by the mean of five days, not the order of the fifth day.

## The target
Today: the move from the entry to the price five days later. Here: the mean of the five moves from the entry to the prices one, two, three, four and five days later (the mean price of the five days over the entry price, less one).
The mean of the five DAILY returns would be today's target again, so it is not that. On the days before 2022 the two targets have a daily rank correlation of 0.89: one coin's jump on the fifth day alone counts a fifth, the first
day counts in all five.

## Arm (`lab/arch/arch_nets.py`)
`many_mean`: `many` with that target; the net, the loss (MASTER's squared error on the day's scaled target), the days, the batches and the book stay. `many_prob_mean` is in the code and is not trained: the owner put the
probability model off to the next day.

## Small first
Seeds 0 and 1, all 16 quarters, on this session's CPU (the Kaggle machines are away; about half an hour). The parent is `many` with the same two seeds, as trained in Round ARCH2 on a T4. Read once, when all 32 files are there.
- **GOES ON** to seeds 2 and 3 if its net is above `many`'s on 2022-24 AND on 2024-26. Otherwise **NO GAIN SHOWN** and it ends here.
- With four seeds: **HELPS** if it is above on both halves and the CI95 of the change over four years is above 0; above on both only: LIKELY.
- Beside: rank IC with the fifth day's move and with the new target, turnover, jump part, correlation with volatility, net without the 5 % / 5 % extreme trades, MASTER.

All these days have been read many times: even HELPS is a candidate for new days and no proof. 2026-07 on and the sealed coins stay closed.

## Amendment (01:22 UTC, before any reading and before any training on the card)
The owner lent an L4 for 20 to 30 minutes and asked to run the experiments quickly. So seeds 0 to 3 are trained at once, for `many_mean` and for `many_prob_mean` (parent: `many_prob` of Round PROB, same seeds), with the data
fetched anew and its fingerprints compared with the local ones. What the CPU has made by then is set aside unread. The first gate falls away; the verdict is the one named for four seeds, for each arm against its own parent:
HELPS, LIKELY, or NO GAIN SHOWN.
(01:26 UTC: the final `many_prob`, first named here for the time left, is not trained today: the owner put it off to the next day.)
