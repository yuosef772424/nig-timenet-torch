# P0-3c: E5 is short the market's beta (b = -0.21, t = -13); a causal beta hedge lifts SR / day 0.073 -> 0.089 and Calmar 1.95 -> 2.51 (q0123): adopted as a book option

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round P0-3b" (02:05 UTC) and "Round P0-3c"
(02:40 UTC, commit 60dc193, after P0-3b was read, before this ran).
Status: FINAL. The hedge passes its rule on both reference groups.

Runs (T4 runtime, CPU only, while Y365d trained):
- `readers/tail_days.py` on Y365 + Y365b (four seeds): `logs_night/p03b_tail_days.txt`.
- `readers/beta_hedge.py` on the netted day files of q0123, Y365x2 and each SE seed, with the market from Y365's TEST
  panels: `logs_night/p03c_beta.txt`.

## Pre-registered rules
P0-3b (description; its guard rule): one leg carries >= 2/3 of the tail loss (yes: the long leg, 71 %), and a
previous-day quintile has a tail rate >= 2x base (no: the largest is 7.8 % against 5.0 %). So there is no
previous-day guard.

P0-3c (E5 maker, per capital, 1246 days, 7 folds):

| series | day mean [block 90 %] | folds | SR / day | maxDD | Calmar | DSR N100 |
|---|---|---|---|---|---|---|
| q0123 raw | +0.149 % [+0.069, +0.243] | 7/7 | 0.0727 | 27.8 % | 1.95 | 0.326 |
| q0123 hedged | +0.171 % [+0.089, +0.270] | 7/7 | 0.0891 | 24.8 % | 2.51 | 0.556 |
| Y365x2 raw | +0.134 % [+0.052, +0.223] | 7/7 | 0.0673 | 29.4 % | 1.66 | 0.262 |
| Y365x2 hedged | +0.151 % [+0.069, +0.242] | 7/7 | 0.0831 | 32.9 % | 1.67 | 0.469 |

- The rule asks for a higher SR, CI > 0, >= 5/7 folds and a higher Calmar on both groups. All hold; Y365x2's Calmar
  holds only barely (1.67 against 1.66).
- **Adopted:** from now on E5 is judged hedged, and the trial count is N = 101.
- Every SE seed's SR rises by 0.012-0.020. The Calmar rises on every seed except Y365x2's pair.

## What the model learned
- The book is market-neutral in dollars but not in beta.
  - Full sample: P&L = a + b x market, with b between -0.17 and -0.25 on every seed (t from -10 to -16).
  - The causal b (previous 90 days) averages -0.21 and is stable in sign.
- So the model goes long coins that move less than the market and short coins that move more.
- Its edge is the intercept, not the beta: a = +0.169 % a day (t +3.1), larger than the raw mean, because the
  market rose over the test days and the short beta cost money.

## Where it is right and where it fails
- The tail days were the beta. On the market's top 5 % days (63), the raw book lost 1.09 % a day; hedged, it made
  +0.42 %.
- P0-3b: E5's worst 5 % of days are market rallies (85 % up, mean +3.6 %), and the long leg carries 71 % of their loss.
- The tail is not predictable from the previous day's market move, size or dispersion: no quintile has more than
  7.8 % tail days, against a base of 5 %.

## The samples it failed on
The 15 worst days (P0-3b) are all market up days, from +2.1 % to +11.5 % (2026-02-25: market +11.5 %, long leg
-70.8 units, short leg -9.4).

## Bias
- The hedge is causal: it uses the previous 90 days of P&L and market only, and pays 0.0004 per unit change of b.
  The full-sample a / b are printed only, not used.
- The market is the equal-weight mean of the 23 coins. A real hedge trades that basket (23 coins at maker) or a
  proxy (BTC + ETH). The proxy's tracking error is not measured here.
- It is selected on the same days it is judged on (one more trial, hence N = 101). Its logic was fixed before it ran,
  from the tail reading.

## Selective use
The hedged book has the same trades plus a basket position of -b units per capital (about +0.21: long the market).

## Why it failed
Not a failure. The named cause of the old tail: **beta exposure that the centred payoff does not remove**. The label
(r minus the timestamp mean) leaves each coin's beta in the target, so the model can earn by picking low-beta longs in
falling markets and pays it back in rallies.

## Next hypotheses
1. **Beta-residual payoff (training):** centre each coin's move by b_coin x market (b_coin from the trailing 30 days,
   causal) instead of by the market mean. The model then learns the residual, not the beta. This is one arm against
   the hedged reference; it is pre-registered before it trains.
2. The DSR at N = 101 is 0.556 (q0123). It still fails 0.95, but the gap halved. At the effective N of about 20 it is
   likely about 0.85 (not computed). Round SE's eight seeds and a beta-neutral book are the next steps toward it.
3. Measure the hedge's tracking error with BTC + ETH only, the cheap real hedge.
