# Competitive experts, round 12c: the long-book check on the transformer arms: the model WITHOUT experts is the best book of the four and passes three of the four conditions; the experts' advantage seen with the GRU does not carry over (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 12c" (before the numbers; the rule of Round 12 unchanged). Runs: `big_a0` (`relative`, transformer, 30 epochs, out `ce1-big_a0_e30/out`, code 9a8bb05) and
`fx3_t` (`relative` + `market` + `fixed3`, regime channel NATR_14, 30 epochs, out `ce1-fx3_t_e30/out`, code c7a9834), seeds 0 / 1, fold 0, TEST 2023-01-06 .. 2023-07-05. Same script (`real_long_book_test.py`): the grid's book
(`p_dir > 0.5`, non-flat rows, strongest 5 % by |mu| over the window, hold of one bar), relative return, maker 0.02 % and 0.08 % a side. Check 0 passed for all four runs: n and the absolute net at 0.08 % a side equal each run's own grid line
(`big_a0`: 602 / 511, +0.4599 / +0.3741 %; `fx3_t`: 575 / 567, +0.4615 / +0.1863 %). Raw `real/results_long_book_t_{a0,fx3,diff}.jsonl`. Nothing was trained. The shared Colab was replaced again: only my own folder was used, the other session's checkouts were not touched.

| seed 0 / 1 | transformer A0 | transformer fx3 (experts) | GRU A0 (round 12b) | GRU fx3 (round 12) |
|---|---|---|---|---|
| grid LONG top5%, 0.08 % a side, a trade | +0.460 / +0.374 % | +0.462 / +0.186 % | +0.229 / +0.271 % | +0.501 / +0.409 % |
| absolute gross / relative gross a trade | +0.620 / +0.239 %, +0.534 / +0.169 % | +0.622 / +0.179 %, +0.346 / +0.044 % | +0.389 / +0.101 %, +0.431 / +0.055 % | +0.661 / +0.178 %, +0.569 / +0.176 % |
| relative net a trade at maker / at 0.08 % | +0.199 / +0.079 %, +0.129 / +0.009 % | +0.139 / +0.019 %, +0.004 / -0.116 % | +0.061 / -0.059 %, +0.015 / -0.105 % | +0.138 / +0.018 %, +0.136 / +0.016 % |
| relative day P&L at maker, mean [90 % CI] | +0.046 [+0.019, +0.070], +0.024 [+0.009, +0.041] | +0.029 [+0.005, +0.052], +0.001 [-0.013, +0.016] | +0.010 [-0.005, +0.026], +0.003 [-0.013, +0.020] | +0.023 [+0.0002, +0.037], +0.025 [+0.013, +0.037] |
| same at 0.08 % | +0.018 [-0.010, +0.042], +0.002 [-0.012, +0.017] | +0.004 [-0.020, +0.028], -0.021 [-0.036, -0.005] | -0.010, -0.019 | +0.003, +0.003 |
| best 10 days' share of the total / mean day without the best 5 % | 0.83, +0.011 % ; 1.04, +0.0006 % | 1.02, +0.001 % ; 24.0, -0.015 % | 1.77, -0.007 % ; 6.0, -0.013 % | 1.05, +0.0003 % ; 0.70, +0.009 % |
| beats random coins / random side (share of 200 draws) | 100 / 100 %, 99.5 / 100 % | 100 / 99.5 %, 81 / 79.5 % | 99.5 / 96 %, 88 / 87.5 % | 100 / 99 %, 100 / 100 % |
| regression on the three rule books: alpha a day [90 % CI] / R^2 | +0.024 [+0.002, +0.042] / 0.38 ; +0.019 [+0.006, +0.033] / 0.07 | +0.013 [-0.003, +0.029] / 0.50 ; +0.0003 [-0.011, +0.014] / 0.02 | +0.005 [-0.004, +0.015] / 0.43 ; -0.002 [-0.012, +0.007] / 0.34 | -0.0003 [-0.011, +0.014] / 0.52 ; +0.011 [+0.001, +0.019] / 0.41 |
| SHORT top5%, relative net at maker | -0.114 / +0.076 % | -0.105 / +0.023 % | -0.311 / -0.218 % | -0.122 / -0.088 % |
| decision rule, conditions that hold (1 / 2 / 3 / 4) | seed 0: yes yes yes NO; seed 1: yes yes yes NO | seed 0: yes yes NO NO; seed 1: NO NO NO NO | seed 0: NO yes NO NO; seed 1: NO NO NO NO | seed 0: yes yes NO NO; seed 1: yes yes yes NO |

**The rule fails for both transformer arms, on condition 4 (concentration in a few days) for `big_a0`, on several for `fx3_t`.** `big_a0` is the closest any arm has come: conditions 1-3 hold on both seeds
(day CI above 0, above 99.5 % of both placebos, alpha CI above 0 with R^2 0.38 / 0.07), and only the concentration fails (the best 10 days hold 83 % / 104 % of the total).

Difference of the daily relative P&L at maker, experts minus no experts (same days, common divisor 20, 5-day block bootstrap 90 % CI; information): seed 0 -0.0114 % [-0.0237, +0.0025]; seed 1 -0.0182 % [-0.0334, -0.0035].
With the transformer the experts are **behind**, separated from 0 on seed 1; with the GRU they were ahead (+0.013 / +0.021 %, separated on seed 1).

## What the model learned
The transformer without experts picks bars and coins well on this book: relative net +0.20 / +0.13 % a trade at maker against -0.04 % for random coins, a positive alpha over the three public rule books on both seeds (+0.024 / +0.019 % a day,
CI above 0) and little of it explained by them (R^2 0.07 on seed 1). The experts' transformer keeps part of that on seed 0 and loses it on seed 1 (relative gross +0.04 %).

## Where it is right and where it fails
Right in the long side of the bars it trades (the relative net at maker is positive and the short side is -0.11 / +0.08 %); it fails at the cost (at 0.08 % a side the day P&L is +0.018 / +0.002 %, CI over 0) and in its concentration: 10 days carry 83-104 % of the total,
and days > 0 are 35-42 % of the window. 61-68 % of the absolute gross is still the market's (relative +0.24 / +0.17 % against absolute +0.62 / +0.53 %). By market volatility tercile (edges from VAL, information only) the relative net a trade is +0.09 / +0.24 / +0.21 % (seed 0) and +0.10 / +0.09 / +0.16 % (seed 1): the same sign in all three.

## The samples it failed on
Not read per coin or per bar. The two things visible: the few bars carrying the total (see the concentration) and the experts' seed 1, whose long book has no relative edge (+0.004 % a trade) and sits at 81 % / 80 % of the placebos.

## Bias
The grid's long side rides the rising window in all four arms; the transformer experts' seed 1 long book is the weakest (absolute +0.35 %), so the market's share is not the whole difference between arms.

## Selective use
Not tried; a cap on the trades per bar (15-18 coins at one bar here) is the rule that would test whether the edge is spread over bars.

## Why it failed
ONE cause for the rule's failure, common to the four arms: the day-level P&L of the long book sits in a few days (best 10 days = 70-600 % of a small total), so the book is a few market-wide events with a small relative edge on top, and none of the books keeps a P&L at 0.08 % a side with its CI above 0.
What differs between arms is the size of that relative edge: it is largest for the transformer without experts.

## Next hypotheses
- The conclusion "the experts help the long book" came from the GRU only and is reversed with the transformer: judge the experts against the same-trunk baseline on many folds, not one, before reading any of it.
- The transformer without experts is the best book of the four on this fold: run the cap on the trades per bar (k = 1-3 per bar) on it first; if the relative net at maker survives with the day CI above 0 and the best-10 share falls below 50 %, train folds 1-6 for this arm under the Round 12 rule.
- The public high-volatility long book is as large as the model's (+0.28 / +0.16 % a trade on the transformer's bars): compare the model with it explicitly (a model that only buys the most volatile coins is not an edge).

## Not verified
One fold of seven, two seeds; the comparison of the arms is on one fold (the sign of the experts' effect flips with the trunk, which is itself the warning); the grid's rows exclude flat outcomes; the divisor P (15-18) is a convention;
the two GRU rows come from rounds 12 and 12b. `close_step --check` and the full test suite were not run after the last commits.
