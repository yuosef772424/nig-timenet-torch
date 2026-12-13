# Competitive experts, round 12b: the same long-book check on the GRU without experts fails more clearly: the relative edge is small, inside the noise, and 74-87 % of the gross is the market's drift (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 12b" (before the numbers; the rule of Round 12 unchanged). Run: `gru_a0` (`relative` + `gru`, 60 epochs), config
`real/gru_a0_e60.json`, out `MyDrive/crypto/nig_timenet_runs/ce1-gru_a0_e60/out`, seeds 0 / 1, fold 0, code c7a9834: the baseline of `competitive-experts-010.md`.
Same script (`real_long_book_test.py`), same book (`p_dir > 0.5`, non-flat rows, strongest 5 % by |mu| over the TEST window, hold of one bar). Check 0 passed:
it reproduces this run's own grid lines, n 554 / 539 and +0.2291 % / +0.2706 % a trade at 0.08 % a side. Raw `real/results_long_book_a0.jsonl`. This round trains nothing.
Next to it, the book of `fx3_g` (the experts, `competitive-experts-011.md`).

| | A0 GRU, seed 0 / 1 | fx3 GRU (experts), seed 0 / 1 |
|---|---|---|
| grid LONG top5% at 0.08 % a side, a trade | +0.229 / +0.271 % (n 554 / 539) | +0.501 / +0.409 % (n 573 / 600) |
| absolute gross a trade | +0.389 / +0.431 % | +0.661 / +0.569 % |
| relative gross a trade | +0.101 / +0.055 % | +0.178 / +0.176 % |
| share of the gross that is the market's | 74 / 87 % | 73 / 69 % |
| relative net a trade at maker / at 0.08 % | +0.061 / +0.015 %, -0.059 / -0.105 % | +0.138 / +0.136 %, +0.018 / +0.016 % |
| relative day P&L at maker, mean [90 % block CI] | +0.0102 [-0.0049, +0.0261], +0.0027 [-0.0128, +0.0202] | +0.0226 [+0.0002, +0.0374], +0.0245 [+0.0129, +0.0372] |
| share of days > 0 / best 10 days' share of the total | 0.27 / 1.77, 0.29 / 6.0 | 0.37 / 1.05, 0.37 / 0.70 |
| mean day without the best 5 % of days | -0.0069 / -0.0134 % | +0.0003 / +0.0091 % |
| beats random coins / random side (share of 200 draws) | 99.5 % / 96 %, 88 % / 87.5 % | 100 / 99 %, 100 / 100 % |
| rule books (reversal / asymmetry / high volatility), relative net a trade at maker | +0.103 / +0.092 / +0.128, +0.100 / +0.147 / +0.135 % | +0.196 / +0.147 / +0.178, +0.172 / +0.134 / +0.146 % |
| regression on the rule books: alpha a day [90 % CI], R^2 | +0.0048 [-0.004, +0.015], 0.43; -0.0020 [-0.012, +0.007], 0.34 | -0.0003 [-0.011, +0.014], 0.52; +0.0105 [+0.0011, +0.0192], 0.41 |
| SHORT top5% relative net at maker | -0.311 / -0.218 % | -0.122 / -0.088 % |

**Decision rule (all on both seeds): fails.** (1) relative net > 0 with the day-block CI > 0: fails on both seeds (CI includes 0). (2) above 90 % of placebos (a) and (b): holds on seed 0 (99.5 / 96 %), fails on seed 1 (88 / 87.5 %).
(3) alpha CI > 0 and R^2 < 0.5: fails on both (the CI includes 0). (4) best 10 days < 50 % and the P&L without the best 5 % of days > 0: fails on both (the best 10 days are 177 % and 600 % of a small total, and the P&L without the best 5 % is negative).

## What the model learned
Less than the experts' arm on this book: against random coins and random sides on the same bars it is above them on seed 0 and only at the 88 % level on seed 1, and its relative gross (+0.10 / +0.06 %)
is about half of the experts' (+0.18 %). The market's share of its gross is as large (74-87 %).

## Where it is right and where it fails
The same place as the experts' book, weaker: the long side on the bars where the whole market rises (the absolute book is +0.35 / +0.39 % a trade at maker, the relative one +0.06 / +0.015 %).
It fails at the cost: -0.06 / -0.11 % a trade relative at 0.08 %, and its SHORT side is worse than the experts' (-0.31 / -0.22 % against -0.12 / -0.09 % relative at maker).

## The samples it failed on
Not read per coin; by market volatility tercile (edges from VAL, information only) the relative net a trade at maker is -0.08 / +0.07 / +0.10 % (seed 0) and +0.00 / +0.05 / +0.00 % (seed 1): nothing stable.

## Bias
The grid's long book wins with the 2023-H1 rising window in both arms; here the share predicted up is 0.50 / 0.49, so the drift enters through the choice of the bars (many coins at once), not through a constant long lean.

## Selective use
Not tried.

## Why it failed
ONE cause, as for the experts: the grid's long profit is the market's move on the bars the book chooses (74-87 % of the gross), and what is left after removing the market is about the size of a public rule's book (the rule books give +0.09 .. +0.15 % a trade against the model's +0.06 / +0.015 %),
is not above random picks on seed 1, and is nothing at 0.08 % a side. The experts' book differs only in degree: its relative net at maker (+0.14 %) is about twice the model's without experts and the only one whose day CI is above 0, but it is also concentrated in a few days and fails the same rule.

## Next hypotheses
- The experts' relative edge is larger than the baseline's on this book (+0.14 against +0.06 / +0.015 % a trade at maker): test it with more folds on fixed settings (the pair `gru_a0` 60 epochs against `fx3_g`), judged on the relative book at maker, with the trades per bar capped, before reading it as skill.
- Cap the trades per bar for both arms (the books put up to 17-20 coins in one bar) so a handful of bars cannot carry the result.
- The public reversal book is the bar to clear: report every future arm's relative book next to it.

## Not verified
One fold, two seeds; the grid's rows exclude flat outcomes (a selection by the realised outcome); the day-P&L divisor P (17 / 19) is a convention; the comparison with the experts' arm is not a test of a difference (no CI on the difference was computed).
`close_step --check` and the full test suite were not run after the last commits.

## Post hoc (owner's question: "did the experts win on almost everything?")
Not pre-registered. The daily relative P&L of the two long books at maker, same days, a common divisor P = 20, difference fx3 minus A0, mean and 5-day block bootstrap 90 % CI:
seed 0: +0.0129 % a day [-0.0077, +0.0261] (the CI includes 0); seed 1: +0.0209 % a day [+0.0078, +0.0352] (above 0). The experts are ahead on this book on both seeds in the means, and the
difference is separated from 0 on one seed of two. Elsewhere the two are close: close rank IC +0.003 / +0.008 (`competitive-experts-010.md`, "helps" not met), the all-rows book -0.136 / -0.150 % against -0.153 / -0.143 %,
coverage the same, the market's share of the long book's gross the same (69-87 %), both below the public reversal rule on the relative book, both failing the same pre-registered rule.
Cautions: the book was examined because the experts' grid looked best (the comparison starts from the favourable arm); the experts' model has more parameters (three experts plus the shared one) than the baseline; |mu| scales differ (std of mu 0.19-0.26 against 0.19), and the top 5 % by |mu| depends on that scale.
Raw: `/content/r12/diff.py` output, not saved in the repository.
