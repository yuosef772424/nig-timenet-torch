# MASTERAGE: the oldest version of MASTER still earns four years later without a new training; the ranking gets weaker with age, and the profit is too noisy to show it

Pre-registration: `docs/audit/2026-12-24-master-age/PREREGISTERED.md`. Tables beside it: `reading.txt`, `after.txt`. The 64 saved weights (16 quarters x seeds 2 to 5) scored every day of 2022-07 .. 2026-06 on
the owner's T4, about 8 minutes, no training. Every saved score came back (rank correlation above 0.999).

Status: FINAL. Rule 1 UNDECIDED, rule 2 HOLDS, rule 3 LARGE. Exploratory: these years have been read many times.

Failure reading: not applicable (no arm was judged: saved versions of one model are compared with each other).

## The rules
Net in % a day of capital, costs and funding charged.
1. **Does it age? UNDECIDED.** Versions at least four quarters old less the fresh one: -0.014 [-0.041, 0.008].
2. **Is it one lucky fit? HOLDS.** The version of 2022Q3, never trained again, earns +0.054 a day over the 16 quarters, CI90 [0.022, 0.081], +0.052 and +0.055 on the two halves. The version that is new
   every quarter earns +0.051.
3. **Memory: large.** On days a version was trained on, its rank IC is 0.229, against 0.062 for the fresh version on the same days, and its book "earns" +0.310 a day against +0.058. **A test on trained
   quarters would show five times the truth.** The lead expected this to be small, because training stops at a loss of 0.95. That was wrong.

| age, quarters | net, old | net, fresh, same days | difference [CI95] | rank IC, old | fresh |
|---|---|---|---|---|---|
| 1 | +0.065 | +0.049 | +0.016 [-0.002, 0.034] | 0.058 | 0.064 |
| 2-3 | +0.049 | +0.052 | -0.003 [-0.021, 0.015] | 0.052 | 0.063 |
| 4-7 | +0.044 | +0.052 | -0.008 [-0.031, 0.014] | 0.041 | 0.061 |
| 8-11 | +0.042 | +0.063 | -0.021 [-0.061, 0.016] | 0.044 | 0.072 |
| 12-15 | +0.047 | +0.037 | +0.010 [-0.071, 0.072] | 0.033 | 0.076 |

## What it means
- **The ranking does age.** Read after the rules: the rank IC of versions four quarters old or older is lower by 0.023 [-0.031, -0.016]. The net does not show it, because it hangs on the ends of the list and is
  far noisier. So the new training each quarter stays; missing one quarter costs little that can be seen.
- **What MASTER learned is not special to one period.** All 15 versions earn on average over their later quarters (+0.012 to +0.121) and 93 of the 120 cells are above 0. The cells of one quarter are not
  independent.
- **A bad quarter belongs to the market more than to the version.** In 2025Q4, 12 of the 14 versions lose; in 2025Q2 and 2025Q3 every version earns.
- The frozen model of the paper book is the 2026Q2 version. Nothing here says that it must be trained again within its first year; its rank IC is the number to watch.

## What was not verified
Ages above four quarters come from fewer and fewer versions (one at age 15). The scores were stored in half precision, which lowers the fresh net from +0.053 to about +0.052; the run gives +0.051. Other
models (OWNMSE) were not read this way.
