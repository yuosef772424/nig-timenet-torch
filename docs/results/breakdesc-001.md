# BREAKDESC: the market of August-December 2026 looks ordinary on six simple states; none separates the break, and E5 lost in 13 of 17 tercile cells

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round BREAKDESC" (commit e3cb048, before it was
computed). A description; its rule decides only whether a gate is pre-registered next.
Status: FINAL. No variable separates.

Runs: `readers/breakdesc.py` (commit 9a0565a), written and run by the Sonnet agent on the Colab CPU, reviewed by the
lead (the window is strictly before the day; the API funding wins a shared settlement). Output:
`$D/logs_live/breakdesc.txt`.
- Daily returns: the 23 coins' `ret_1d` at the 00:00 bars, 1383 days. One E5 day (2026-10-01) has no 00:00 row.
- A day needs at least 20 of its 30 window days (20 of 1384 days undefined, at the fold starts).
- Periods by days with an E5 value: GOOD 1126, DIP 92, BREAK 128 (fold 7 and sealed days from 2026-08-01).

## Pre-registered rules
| variable (trailing 30 days) | GOOD 5 / 50 / 95 % | GOOD mean | DIP mean | BREAK mean | separates |
|---|---|---|---|---|---|
| DISP (cross-section sd of daily returns) | 0.0157 / 0.0233 / 0.0427 | 0.0251 | 0.0241 | 0.0251 | no |
| CORR (mean pairwise correlation) | 0.41 / 0.65 / 0.80 | 0.635 | 0.742 | 0.586 | no |
| BTCVOL (daily sd) | 0.0136 / 0.0226 / 0.0372 | 0.0234 | 0.0281 | 0.0212 | no |
| BTCRET (30-day sum) | -0.184 / +0.025 / +0.307 | +0.038 | +0.032 | -0.011 | no |
| MKT (equal-weight, 30-day sum) | -0.235 / +0.018 / +0.366 | +0.028 | -0.009 | -0.007 | no |
| FUND (mean rate per settlement) | -0.00005 / +0.00003 / +0.00021 | +0.00005 | +0.00001 | +0.00003 | no |

## What the model learned
Nothing new about the model: this reads the market. The break period sits near the middle of the history on every one
of the six states. Dispersion is exactly the history's mean; correlation, BTC volatility and funding are a little
lower; BTC and the market drift slightly down. No state is outside the history's 5-95 % range.

## Where it is right and where it fails
Printed only, E5 maker day mean by tercile (cut on folds 0-6):
- In folds 0-6 E5 earns in every tercile of every variable. It earns least at high correlation (+0.136 % against
  +0.29 %) and at low funding (+0.059 % against +0.40 % at high funding).
- In BREAK it loses in 13 of the 17 non-empty cells. The four exceptions are small or short: low DISP (+0.10 %,
  31 days), low BTCVOL (+0.08 %, 50 days), high BTCVOL (+0.31 %, 10 days) and mid MKT (+0.30 %, 27 days). No tercile
  holds the loss.

## The samples it failed on
BREAK's days fall mostly in the low-correlation tercile (91 of 128) and the middle funding tercile (120 of 128). In
folds 0-6 those terciles earned +0.29 % and +0.23 % a day. The same states paid then and lose now.

## Bias
- Six simple states, 30-day windows. A faster state (a week), the order book, the listings and delistings, or flows
  (ETF, stablecoin supply) are not measured.
- The BREAK window starts on 2026-08-01 by the eye of FACTATTR's rolling table; fold 7's first weeks are not in it.

## Selective use
No gate: the rule pre-registers one only for a separating variable. The low-funding tercile's weak history
(+0.059 %) is not a gate candidate: BREAK has almost no days there.

## Why it failed
**One named cause, by elimination: the break is in the cross-sectional relation the model learned, not in the market's
level, volatility, correlation or funding.** The same market states that paid in 2023-2026 lose since August 2026. A
regime gate built on these states would not have stopped it.

## Next hypotheses
1. **PAPERFWD:** the only test left for this family is forward days. If the relation returns, the journal shows it.
2. **What the model's alpha is** (FACTATTR's 67 %): which coins and which inputs carried it in folds 0-6 against the
   break (a per-coin and per-input attribution of E5's alpha). If it was one group of coins (for example the
   large-cap alts against BTC), the break is a change in that group's behaviour.
3. **The field:** the wider universe from June 2026 would show whether the break is specific to these 23 coins.
