# Competitive experts, round 9: the entry / exit book test on the real-data models: no model has a book after cost, and the no-expert model's signal is largely the last-bar reversal rule (a look, rule C5)

Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md`, "Round 9" (before the numbers). Script
`real_book_tests.py`; compact numbers `real/results_books_summary.jsonl` (the full per-run file stays on the Colab disk and
is rebuilt by the script). Models: the fold-0 runs of rounds 4b (transformer), 5 (GRU, 30 epochs) and 6 (GRU, 50 epochs),
`a0` and `c4nb`, seeds 0 / 1; TEST 2023-01-06 .. 2023-07-05, 23 coins, 1047 bars, 175 days.
Rules of OUR model, not of the pasted study: one candle (4 h); a trade enters at the signal bar's close and leaves one bar
later (`y_ret`); side and strength come from the class output (`p_dir`: long if > 0.5, strength `|p_dir - 0.5|`); per bar the
strongest 20 % of the coins enter (5235 trades). Rule books have the same shape: side = direction x sign of a trailing feature,
strength = its magnitude, direction (momentum or reversal) chosen on VAL: last bar return -> reversal, last day return ->
reversal, last 5 days return -> momentum, last-bar asymmetry -> momentum.

| TEST, 20 % book (seed 0 / 1) | gross per trade | net per trade at 0.02 % a side | net per trade at 0.08 % a side [90 % CI] | winning days (gross) |
|---|---|---|---|---|
| transformer A0 | +0.034 / +0.037 % | -0.006 / -0.003 % | -0.126 / -0.123 % [-0.19, -0.07] / [-0.19, -0.05] | 0.54 / 0.55 |
| transformer C4NB | -0.013 / -0.007 % | -0.053 / -0.047 % | -0.173 / -0.167 % | 0.50 / 0.48 |
| GRU A0, 30 ep | +0.031 / +0.042 % | -0.009 / +0.002 % | -0.129 / -0.118 % | 0.57 / 0.58 |
| GRU C4NB, 30 ep | +0.011 / -0.004 % | -0.029 / -0.043 % | -0.149 / -0.164 % | 0.50 / 0.54 |
| GRU A0, 50 ep | +0.006 / +0.013 % | -0.034 / -0.027 % | -0.154 / -0.147 % | 0.58 / 0.54 |
| GRU C4NB, 50 ep | +0.048 / +0.003 % | +0.008 / -0.037 % | -0.112 / -0.157 % [-0.20, -0.01] / [-0.21, -0.09] | 0.55 / 0.53 |
| rule: last bar return (reversal) | +0.078 % | | | |
| rule: last-bar asymmetry (momentum) | +0.074 % | | | |
| rule: last day return (reversal) / last 5 days (momentum) | -0.004 / -0.025 % | | | |
| always long, all rows | +0.027 % | | | |
| the model's strengths with random sides (30 draws) | -0.012 .. +0.010 % | | | |

The gross CIs of the model books (90 %, 5-day blocks) all contain 0 (for example +0.034 [-0.026, +0.089], GRU C4NB 50 ep seed 0
+0.048 [-0.042, +0.149]); the rules' gross CIs are as wide (about +-0.06).

Pre-registered rule: "has a book" = net per trade at 0.08 % a side above 0 with the CI excluding 0 on both seeds: **no model,
every net is below 0 and, for A0 and GRU, the CI excludes 0 on the negative side**. "Not crowded" (gross above every rule,
residual after the rules >= 70 % of the model's daily gross): **not met**: the last-bar reversal rule and the asymmetry rule
have a higher gross per trade (+0.078, +0.074) than any model book (<= +0.048), the difference inside the noise, so the
tests cannot say the model is better than them, only that it is not shown better.

## What the model learned
The no-expert model's signal is a rule most of the way: its Spearman correlation with the last-bar return is -0.70 .. -0.82
(reversal) and with the last-bar asymmetry +0.61 .. +0.75, and the daily gross of its book is explained by the four rule
books at R^2 0.51 .. 0.63. The experts' signals are less rule-like (correlations -0.19 .. -0.52, R^2 0.06 .. 0.19) and not
better (hit rate 0.500 .. 0.510 against A0's 0.519 .. 0.532 on all rows).

## Where it is right and where it fails
It is right a little more often than not on all rows (hit 0.52 .. 0.53 for A0) and that does not survive cost: the gross
per trade of +0.03 .. +0.04 % is a quarter of the round trip of 0.16 % at the project's cost and about equal to the 0.04 %
of a maker-like cost. The 50-epoch GRU A0 is lower than the 30-epoch (gross +0.006 / +0.013 %), as its IC was.

## The samples it failed on
Not read per coin or hour here (the study text mentions funding hours: not done).

## Bias
Always long earns +0.027 % gross per trade over these rows; the A0 books are above it by +0.00 .. +0.015 %: no edge over
the drift that the CIs can separate.

## Selective use
The 20 % filter on the class strength is the selection used; the 5 % and 100 % books are in the full file, not read here.

## Why it failed
A one-candle horizon with a signal that is mostly the last-bar reversal leaves a gross edge of a few hundredths of a percent
per trade, below any realistic round-trip cost; the experts add dispersion and take the edge to zero (gross -0.013 .. +0.011 %
except one 50-epoch run at +0.048 % with a CI over 0). This is the same cause as the IC rounds: the rank skill is real but small.
The residual-after-rules statistic of the pasted study is not stable here (the model's daily gross is smaller than the
rules', so the residual share runs from -7 to +3): it is not used.

## Next hypotheses
- Longer hold (the study holds 5 bars): our model predicts one bar, so it would need a 5-bar head; not available.
- Train the class head on the relative return (the pasted study's own finding: the decision head trained on absolute return
  while the book is judged relative): check how `p_dir` is trained here (target `relative`?) before any change.
- Use the rule that explains most of A0 (last-bar reversal, +0.078 % gross) as the baseline every later model must beat in
  this test; it costs nothing.

## Not verified
One fold, two seeds; the full-share 5 % and 100 % books; the maker-cost CI; per-hour (funding times) and per-coin splits;
the book of the E5 models (their tables are not saved); no execution realism (queue position, fills).
