# Competitive experts, round 12: the fold-0 LONG top5% book is mostly the market's drift on the bars it picks; the pre-registered rule fails on both seeds, so folds 1-6 are not trained (a look, rule C5)

Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md`, "Round 12" (commit 320147d, before any number; the rule verbatim).
Run the grid came from: the H12 GRU arm `fx3_g` (config `real/fx3_g_e60.json`, out `MyDrive/crypto/nig_timenet_runs/ce1-fx3_g_e30/out`, seeds 0 / 1,
fold 0, TEST 2023-01-06 .. 2023-07-05, code c7a9834). Script `real_long_book_test.py`; raw `real/results_long_book.jsonl`, `real/results_long_book_extra.jsonl`.
The grid's book (`eval/battery.py::trade_grid`): rows with `p_dir > 0.5` and a non-flat realised outcome, the strongest 5 % by |mu| over the whole TEST
window (not per timestamp), return `y_ret` of the next 4 h bar: **a hold of one bar**. Check 0 passed: the script reproduces n 573 / 600 and +0.5007 % / +0.4089 %
at 0.08 % a side. (In this note "book" is a trading book; the synthetic E5 environment is not used here.)

| | seed 0 | seed 1 |
|---|---|---|
| grid book, absolute gross a trade | +0.661 % | +0.569 % |
| same book, relative gross (coin minus the equal-weight mean of the bar) | +0.178 % | +0.176 % |
| relative net a trade, maker 0.02 % a side / 0.08 % a side | +0.138 % / +0.018 % | +0.136 % / +0.016 % |
| relative day P&L at maker, mean [90 % block CI] (% of capital, P = 20 / 19 slots) | +0.0226 [+0.0002, +0.0374] | +0.0245 [+0.0129, +0.0372] |
| same at 0.08 % a side | +0.003 [-0.020, +0.018] | +0.003 [-0.010, +0.015] |
| share of days > 0 (all 175 days) | 0.366 | 0.366 |
| share of the total from the best 10 days | 1.05 | 0.70 |
| mean day without the best 5 % of days | +0.0003 % | +0.0091 % |
| placebo (a) random coins: mean net a trade, 90th percentile, share of draws the model beats | -0.043 %, +0.017 %, 100 % | -0.036 %, +0.015 %, 100 % |
| placebo (b) random side: same | -0.039 %, +0.054 %, 99 % | -0.041 %, +0.032 %, 100 % |
| placebo (c) always long absolute, maker | +0.621 % | +0.529 % |
| rule books, relative net a trade at maker (reversal / asymmetry / high volatility) | +0.196 / +0.147 / +0.178 % | +0.172 / +0.134 / +0.146 % |
| regression of the model's daily P&L on the three rule books: alpha a day [90 % CI], R^2 | -0.0003 % [-0.011, +0.014], 0.52 | +0.0105 % [+0.0011, +0.0192], 0.41 |
| SHORT top5% on the relative return, net a trade at maker / 0.08 % | -0.122 % / -0.242 % | -0.088 % / -0.208 % |

**Decision rule (all four on both seeds): fails.** (1) relative net > 0 with the day-block CI > 0: holds on both seeds. (2) above 90 % of placebos (a) and (b): holds on both.
(3) alpha CI > 0 and R^2 < 0.5: fails on seed 0 (CI includes 0, R^2 0.52), holds on seed 1. (4) best 10 days < 50 % of the total and the P&L without the best 5 % of
days > 0: **fails on both seeds** (105 % and 70 % of the total sit in 10 days). **No training of folds 1-6.**

## What the model learned
It chooses coins and bars whose realised return is above random: against random coins on the same bars the relative book beats 99-100 % of 200 draws (+0.14 % a trade at maker
against -0.04 %), and the SHORT side on the same rule loses (-0.09 .. -0.12 %). But most of the grid's +0.50 % is not that: 69-73 % of the book's gross (absolute +0.66 / +0.57 %, relative
+0.18 / +0.18 %) is the market's own move on the bars it traded.

## Where it is right and where it fails
Right on the volatile-and-rising bars it buys many coins on: the market's equal-weight mean return averages +0.48 % / +0.39 % over the trades (+0.027 % over all 1047 bars); the 10 busiest bars
(up to 20 coins at once) average +0.92 % / +0.35 %. It fails to turn this into a book that survives cost: at 0.08 % a side the relative day P&L is +0.003 % with the CI over 0, and the P&L is in a few days
(best 10 days = 70-105 % of the total; days > 0 are 37 % of the window). By market volatility tercile (edges from VAL, information only) seed 0 is +0.13 / +0.37 / -0.04 % a trade and seed 1 +0.17 / +0.14 / +0.12 %: not stable.

## The samples it failed on
The bars the book does not trade (it trades 186 / 173 of 1047 bars) and its SHORT side (-0.12 / -0.09 % a trade relative). The relative edge is not larger on the busiest bars (+0.10 / +0.12 % a trade
there against +0.21 / +0.20 % elsewhere): the crowded bars carry the market's drift, not the coin selection.

## Bias
The long side only: the book is long by construction (`p_dir > 0.5`) and its win comes with the rising 2023-H1 window; the SHORT top5% loses on the same kind of rows (-0.38 % absolute in the grid).
The model's trade-weighted market mean on traded bars is 14-18 times the all-bar mean; 58-61 % of traded bars have the market up (the up share of all bars is 51 %): a weak market-timing signal, concentrated in a handful of bars, whose
size two seeds on one fold cannot establish.

## Selective use
Not tried here. A cap on the trades per bar (the book puts up to 20 coins in one bar) would stop one bar from carrying the result and is the natural selective rule.

## Why it failed
ONE cause: the grid's +0.50 % is market beta collected by the choice of bars (many long positions at once on bars where the whole market then rises), and what is left after removing the market
(+0.18 % gross, +0.14 % at maker, about 0 at 0.08 %) is not above a public last-bar-reversal book on the same bars and counts (+0.20 / +0.17 %), is two thirds explained by the three rule books on one seed
(R^2 0.52), and sits in a few days.

## Next hypotheses
- A market-neutral version judged at the cost it would pay: long the selected coins and short the equal-weight basket (the relative return, but with the basket's cost counted); it is +0.14 % at maker, ~0 at 0.08 %: only a maker-fill setup can use it, so the fill probability of limit orders on the selected rows has to be measured first (the battery's limit-order section reports 45 % fills).
- Cap the trades per bar (for example the strongest k coins of a bar, k = 1-3) so that the book is judged on the coin choice across many bars, and re-run this rule: tests whether the +0.14 % relative edge is spread over bars or sits in the crowded ones.
- Beat the public reversal rule on the relative return as the bar to clear before spending more folds: train the next arm (or a loss on the relative return of the class head) and test it on fold 0 against this rule first, since a rule that costs nothing already matches the book.
- Only if (1)-(2) show a relative edge that the rule books do not explain, train folds 1-6 and apply this rule pooled (>= 5 of 7 folds > 0).

## Not verified
One fold (7 are specified in the brief), two seeds; the day P&L divisor P (max concurrent positions: 19 / 20) is a convention; flat rows are excluded from the grid's rows (a selection by the realised outcome that flatters), placebos (a) and rules draw
from non-flat rows for the same reason; the market-timing description is post hoc (`real_long_book_test` extra: bars traded, market mean on them); no fills, queue or funding modelled. `close_step --check` and the full test suite were not run after the last commits.
