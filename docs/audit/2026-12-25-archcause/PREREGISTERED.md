# ARCHCAUSE (2026-12-25, before `base` or `many` is read on these days): which part of `many_vol` failed on 2026-07 to 2026-11?

Owner 2026-12-25: read the base model and `many` on these months. Known already: `many_vol` -0.054 % a day, MASTER +0.070 (`docs/audit/2026-12-25-manyvol-paper/late.txt`).

## The run
`base` and `many`, seeds 20 to 23, the fold of 2026Q2, trained as `many_vol` was and kept (`lab/arch/arch_freeze.py`). Days 2026-07-01 to 2026-11-30, the open coins, the XS1 book. Read once. Beside them
the frozen `many_vol` and MASTER, and MASTER with its linear part in the volatility rank taken out.

## How it is read: the way from MASTER to `many_vol` in three steps, each paired by day, CI95
1. **Our network and its training:** `base` less MASTER.
2. **The last day and the 16 members:** `many` less `base`.
3. **The neutral score:** `many_vol` less `many`; MASTER less its volatility part against MASTER says whether another model has it too.

The three add up to `many_vol` less MASTER. The cause is the step with the largest loss. It is SHOWN if its CI95 is under 0, otherwise only LIKELY. If no step takes half of the loss, there is no single cause.
Printed beside: rank IC, long and short leg, jump part, correlation with volatility, months, single seeds, and the net without the worst and best 5 % of trades.

## What it costs and cannot show
These 153 days are spent for all of our arms after this; nothing chosen from them can be judged on them again. One stretch of five months has a standard error of about 0.05 a day, so only a large step can be shown.
