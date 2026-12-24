# Round MASTERAGE (2026-12-24, before any number exists): the 16 versions of MASTER on the quarters of the others

Owner, 2026-12-24: were the models tested on the other quarters, on which other versions were trained? They were not. MASTER is trained again for every quarter, and each version was read only on the quarter
right after it. The weights of all 64 are saved (16 quarters x seeds 2 to 5), so no training is needed.

**Status of the evidence:** exploratory, on four years read many times. Unsealed coins, days before 2026-07-01. It can say whether MASTER ages and whether its result hangs on one lucky fit. It cannot show
that MASTER earns.

## Design
Every version scores every day of 2022-07 .. 2026-06 with its own weights and the input scaling of its own training days. Signal: the mean of the four seeds' daily ranks. Book, costs and universe as in XS1.
A version for quarter v was trained on days up to about 187 days before v. So:
- **LATER** quarters (test quarter t at or after v): never seen, a fair test. Age = t - v, from 0 (the recorded result) to 15 quarters.
- **EARLIER** quarters (t at least three before v): the version was trained on them. That is memory and not skill; it is reported apart and never counts as a result.
- t one or two quarters before v: the gap kept free for validation; not used here.

Before reading, each version on its own quarter must give back the saved scores (rank correlation above 0.999).

## The rules
Net in % a day; the paired difference is an old version less the fresh one on the same days, blocks of 10 days, CI95.
1. **Does it age?** Old = the mean over all versions at least 4 quarters old, day by day, 2023-07 .. 2026-06. AGES if the CI95 of the difference is below 0. DOES NOT AGE MUCH if the CI95 lies above -0.020.
   Otherwise UNDECIDED.
2. **Is it one lucky fit?** The oldest version (2022Q3, never trained again) over all 16 quarters. HOLDS if its net has a CI90 above 0 and both halves are above 0. FAILS if the net is at or below 0.
   Otherwise WEAK.
3. **Memory:** rank IC of the versions on the days they were trained on, less the rank IC of the fresh version on the same days. Large if above 0.05. Information.

## Expected by the lead
Rule 1: does not age much 35 %, undecided 45 %, ages 20 %. Rule 2: holds 40 %, weak 45 %. Rule 3: small, because training stops at a loss of 0.95.
