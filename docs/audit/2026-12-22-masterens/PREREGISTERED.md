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
