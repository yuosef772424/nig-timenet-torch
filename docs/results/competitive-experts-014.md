# Competitive experts, round 13: a cap of 1-3 trades per bar on the transformer without experts: the relative edge per trade does not grow with the cap, conditions 1-3 hold at k = 3 on both seeds, condition 4 fails everywhere, no value of k passes: no training (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 13" (before the numbers). Primary arm `big_a0` (transformer, `relative`, 30 epochs, out `ce1-big_a0_e30/out`, seeds 0 / 1, fold 0, TEST 2023-01-06 .. 2023-07-05). Book = the grid's LONG
book (`p_dir > 0.5`, non-flat rows, strongest 5 % by |mu|, hold one bar), then at each bar only the `k` rows with the largest |mu|, k in {1, 2, 3}; relative return, maker 0.02 % a side, the four conditions of Round 12, divisor P = k.
Script `real_long_book_test.py --cap K [--honest]`, summary `real_cap_summary.py`, raw summary `real/results_cap_summary.jsonl`. Check 0 (the uncapped book) reproduced the round 12c numbers for all four arms (e.g. `big_a0` 602 / 511 trades,
+0.4599 / +0.3741 % at 0.08 % a side). Nothing was trained; CPU only, on the Colab with my own folder `/content/r13`.

`big_a0`, grid book, seed 0 / seed 1 (relative net at maker; day P&L at maker with 5-day block-bootstrap 90 % CI; conditions 1 2 3 4, 1 = holds):

| k | trades | relative net a trade | day P&L mean [CI] | best 10 days / total | placebo a / b beaten | alpha CI, R^2 | conditions |
|---|---|---|---|---|---|---|---|
| none (round 12c) | 602 / 511 | +0.199 / +0.129 % | +0.046 [+0.019, +0.070] / +0.024 [+0.009, +0.041] | 0.83 / 1.04 | 100 / 100, 99.5 / 100 % | [+0.002, +0.042] 0.38 / [+0.006, +0.033] 0.06 | 1 1 1 0 / 1 1 1 0 |
| 1 | 251 / 234 | +0.199 / **-0.028** % | +0.286 [+0.034, +0.538] / -0.038 [-0.225, +0.167] | 1.04 / none | 99.5 / 99 %, 62 / 61 % | [-0.084, +0.344] / [-0.201, +0.204] | 1 1 0 0 / 0 0 0 0 |
| 2 | 382 / 341 | +0.212 / +0.089 % | +0.232 [+0.072, +0.398] / +0.087 [-0.007, +0.189] | 0.91 / 1.68 | 100 / 100, 98.5 / 94 % | [+0.002, +0.301] 0.42 / [-0.013, +0.172] 0.08 | 1 1 1 0 / 0 1 0 0 |
| 3 | 464 / 402 | +0.219 / +0.125 % | +0.194 [+0.068, +0.312] / +0.096 [+0.028, +0.173] | 0.85 / 1.13 | 100 / 100, 98.5 / 99 % | [+0.017, +0.191] 0.34 / [+0.011, +0.147] 0.06 | 1 1 1 0 / 1 1 1 0 |

(Day P&L in % of the capital behind k trades, so a row is not comparable with another row's size; at the common divisor 20 the mean day P&L is +0.034 / +0.019 % uncapped, +0.014 / -0.002 % at k = 1, +0.023 / +0.009 % at k = 2, +0.029 / +0.014 % at k = 3.)

**Decision (rule of Round 13): no `k` passes** (k = 1 and k = 2 fail on seed 1 already at conditions 1-3; k = 3 passes 1-3 on both seeds and fails condition 4 on both). The arm does not survive; no training of folds 1-6.

Information arms (trigger nothing):
- `fx3_t` (transformer experts): fails every `k` on seed 1 (relative net -0.03 .. +0.01 % a trade, placebo 60-80 %).
- `gru_a0`: only seed 0 at k = 2 holds conditions 1-3; seed 1 has no edge (+0.03-0.05 % a trade).
- `fx3_g` (GRU experts): conditions 1 and 2 hold on both seeds at every k (relative net +0.20-0.27 % a trade, day CI above 0), condition 3 fails (alpha CI includes 0), condition 4 fails (best 10 days 0.9-1.1 of the total).
- Honest variant (no `dir_true != 0` filter, so no row picked by its realised outcome): numbers equal the grid book's to the second decimal for all four arms (e.g. `big_a0` k = 2: +0.208 / +0.091 % against +0.212 / +0.089 %). The outcome filter of the grid does NOT flatter the relative edge.

Post hoc, information only (`real_cap_cond4.py`, `real/results_cap_cond4.jsonl`): condition 4 against pure chance. `big_a0`, k = 3, 175 days (114-124 with trades): the daily mean has t = 2.8 / 2.1 and the observed best-10 share is 0.85 / 1.13; a Gaussian
daily series with the same mean, sd and length gives a median best-10 share of 0.59 / 0.77 (5-95 %: 0.38-1.34 / 0.44-2.59). The observed share sits inside that band. With t near 2.5 over 175 days a series stays under 0.5 only in its luckiest tail, so condition 4 is nearly a
demand for t >= 4, not a test of spreading over days.

## What the model learned
Inside a bar the model's |mu| ranking carries little relative edge beyond which bars it trades: the relative net a trade is flat in k (+0.20 / +0.21 / +0.22 % on seed 0 and -0.03 / +0.09 / +0.13 % on seed 1) although the cap keeps only the strongest coins of each bar.
Seed 1's single most confident coin per bar earns nothing (placebo 61-62 %). Seed 0 keeps its edge at k = 1.

## Where it is right and where it fails
Right in its long book at k = 2-3 on seed 0 and k = 3 on seed 1 (conditions 1-3 hold, placebos beaten above 98 %); it fails at the top: where it is most confident (k = 1) seed 1 is not above chance. Days > 0 stay at 31-42 %.

## The samples it failed on
Not read per coin or per bar this round. The visible fact: seed 1 at k = 1 and 2 (the highest-|mu| coins of the bars).

## Bias
Unchanged from round 12c: the long side of a window that rose; the relative return takes the window's drift out, and a capped book is smaller, not less long.

## Selective use
Done in this round: a cap per bar (k = 1-3). Result: it does not concentrate the edge, so it is not a selection that makes the book pay; at the day level it only shrinks the book (day P&L at the common divisor falls from +0.034 / +0.019 % to +0.029 / +0.014 % at k = 3).

## Why it failed
ONE cause: the book's edge per trade (+0.1-0.2 %, relative, at maker) is small against the day-to-day spread of its P&L (sd 0.6-1.2 % a day at k = 3 / k = 2), so a few days carry most of the total and the day t-statistic is about 2-3 on seed 0 and about 1.3-2 on seed 1.
The cap changes the number of trades, not the edge a trade carries, so it does not cure this; it also does not hurt it at k = 3. Condition 4 turned out to be close to unreachable at this signal-to-noise and adds little over condition 1 (the post-hoc numbers above); it was pre-registered
and is applied as written.

## Next hypotheses
- More data, not more selection: judge `big_a0` at k = 3 on the other six folds (this round's cap has a fair chance: conditions 1-3 hold on both seeds of fold 0). That needs training and the pre-registered rule says no; it needs the owner's decision to change the rule (see below).
- Replace condition 4 by a pooled t-statistic over folds (or by "fold P&L > 0 in >= 5 / 7 folds", already the pooled rule) before another round; keep the day CI and the two placebos.
- Train the class head and `mu` on the relative return (check how `p_dir` is trained first): today the model is asked about absolute direction, and half of the book's gross is the window's drift.

## Not verified
One fold of seven, two seeds, one trunk for the primary arm; k = 1-3 chosen in advance but one of them (k = 3) is the only one that keeps conditions 1-3 on both seeds, so reading "k = 3 works" is a pick of the favourable value; the divisor P = k is a convention;
the cond-4 calibration uses a Gaussian (the daily P&L is not Gaussian). `close_step --check` and the full test suite were not run after the last commits; the capped numbers come from a script option added this round (`--cap`), and the uncapped check 0 matched the previous round's numbers exactly.
