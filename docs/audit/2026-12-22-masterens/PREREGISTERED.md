# Round MASTERENS (2026-12-22 22:50 UTC): the mean of four new MASTER trainings, before any of them has run

Why: in Round XS1 MASTER failed because its seeds differ (net +0.073 and +0.032 % a day in 2024-26), and it earned on both seeds in 2022-24 as well (+0.020 and +0.038;
`docs/handoff/2026-12-22-xs1-gpu-runs.md`). One training is a draw; a book would hold the mean of several. Seeds 0 and 1 have been read, and the good
number of seed 0 is why this round exists, so **they are left out**: the signal is the mean of the daily percentile ranks of seeds 2, 3, 4 and 5.

Everything else is Round XS1's: official module, loss, stop rule, inputs, universe, book, costs, funding, quarters. The weights are now saved.

## Condition to continue
SHUFFLE of XS1 (amendment 4) must pass. If it fails, these trainings are stopped and the harness is examined instead.

## Step 1, necessary and not sufficient (both spans have been read for other signals)
Spans: E = 2022-07 .. 2024-06, J = 2024-07 .. 2026-06. The mean of the four seeds must have:
1. net above 0 on E and on J at 0.08 % a side, and at 0.15 % over the four years together;
2. over the four years together: 5-day block CI90 above 0, at least 11 of 16 quarters above 0, and a Sharpe above RIDGE, REV5, MOM30, LOWVOL and CARRY;
3. each of the four means that leave one seed out: net above 0 on E and on J;
4. absolute beta below 0.10, no coin above 15 % of the summed P&L, net above 0 on the more liquid half.

## Step 2, the exam, opened once and only after the owner agrees
The frozen weights, no change of any kind: (a) the 183 sealed coins over the four years, (b) the unsealed coins from 2026-07-01 on. Pass: net above 0 on both, and the
block CI90 above 0 on (a). (b) is about six months and too short for a CI. A fail closes MASTER on daily bars.

## The lead's expectation
Step 1: two chances in three. The exam: one in three. Expected size 0.03 to 0.05 % a day, about 10 to 18 % a year on paper before slippage, with falls of 10 to 15 %.

## Amendment 1 (2026-12-23, after step 1 passed, before any sealed coin or any day from 2026-07-01 on was fetched or read)
In force only once the owner agrees. Reason: on random sets of 183 unsealed coins the pass rule above would fail an edge as large as step 1's in 70 % of cases
(`docs/results/masterens-001.md`), because 10 % of about 40 coins is four a side.
1. (a) trades 20 % a side among the sealed coins. (b) keeps 10 %.
2. Scoring: seeds 2 to 5, each quarter with its own saved weights and the input scaling of its training days; days from 2026-07-01 on use the weights of 2026Q2. Sealed and
   unsealed coins are scored together, as they would be live, then ranked; the books of (a) hold only sealed coins, those of (b) only unsealed ones.
3. **PASS:** (a) net above 0 with CI90 above 0, and (b) net above 0. **FAIL:** (a) net at or below 0. **UNDECIDED:** anything else; then no claim is made, and only a paper
   book on new days can settle it.
4. One reading. The number is published whatever it is, and the sealed coins and these days are spent afterwards.

If the edge is real, (a) passes about half of the time and its net is almost never below 0; a random signal has a net above 0 one time in ten and passes almost never.

**The owner agreed to amendment 1 and to the opening on 2026-12-23**, after a round of our own model (`docs/audit/2026-12-23-direct158/PREREGISTERED.md`) is read.
