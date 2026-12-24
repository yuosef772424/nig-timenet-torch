# TRENDLS (2026-12-24, before its run): does a market timer, long and short at 20 %, improve our daily book?

Ordered by the owner on 2026-12-24. Row TRENDLS of `docs/plans/IDEAS.md`, from `docs/results/markettime-001.md`. CPU, saved scores (`lab/xs/xs_overlay.py`).

**What is already known:** after the verdict of MARKETTIME the timer `own`, centred with its mean of all four years, took the Sharpe of the daily book from 1.51 to 1.65. Its mean exposure is 0.50, so the
causal centre below will give nearly the same number. New here are the control, the two spans, the moved copies, the second book and the BTC form. So a pass is a reason for paper and never a proof.

## The books
- DAILY: the beta-neutral book of our six seeds (LONGTRAIN), which decides. MASTER (four seeds) is the second reading.
- OVERLAY: 20 % of capital times (exposure less 0.5), so between 10 % short and 10 % long of the equal-weight basket. The exposure is the place of today's level among the 180 VAL days before the
  quarter, held five days, as in MARKETTIME; 0.5 is its usual level by construction and uses no later day.
- One account: the weights are added, then traded at 04:00 UTC at 0.08 % a side, with funding.
- Two timers. MODEL: `own`, both seeds. TREND: the mean exposure of the 20, 30, 60 and 90-day trend rules, all four that were looked at, so that the best one is not picked.
- Moved copies: the same exposure shifted in time by 30 days or more, 200 draws.

## The rule, once, for each timer, on our six-seed book
- **WORTH PAPER:** the Sharpe over four years rises by 0.05 or more, it rises on 2022-24 and on 2024-26, the max drawdown is not more than 1 point larger, the rise beats 90 % of the moved copies,
  and it is above 0 with MASTER too. If the CI95 of the rise (paired, 10-day blocks) is also above 0, it is **PROVEN ON THESE DAYS**.
- **NOT WORTH IT:** the Sharpe does not rise over four years, or beats less than 80 % of the moved copies.
- **UNDECIDED:** anything else.
- **Which one:** if both are worth paper, the simple rule is taken, unless the CI95 of MODEL less TREND is above 0. A net is not kept for what four lines do.
Information only: the overlay on BTC alone (a small account cannot hold 165 coins), 10 % and 30 %, each year.

## Expected
MODEL worth paper 45 %, undecided 45 %, not worth it 10 %. TREND 30 %, 45 %, 25 %. Proven for either: 5 %.
