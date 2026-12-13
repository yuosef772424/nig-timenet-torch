# C1: the adopted E5 book is not a plain public rule; five simple rules built the same way lose at maker

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round C1" (2026-12-08 21:58 UTC, commit
5b1e5a8, before it ran).
Status: FINAL for C1. No training.
Failure reading: not applicable (an audit of the adopted book, not an arm; it found no exposure by its rules)

Run: `docs/audit/2026-12-06-mx-real-4h/readers/c1_crowding.py` on Y365's four seeds (`modular-rolling-y365-001` and
`modular-rolling-y365b-001`). It ran on Colab from 21:59 UTC, at low priority beside the X1 arm. Output:
`MyDrive/crypto/nig_timenet_runs/logs_roundx1/c1_crowding.txt`.

The owner's question (2026-12-08): does the model rely on plain patterns that institutions and whales trade away?

## Pre-registered rules
The book is exposed to a public pattern if either holds:
- the best rule's mean day is >= 70 % of E5_sd's;
- E5's alpha on the five rule books has a 90 % CI that holds 0.

Day P&L is on ens_books' scale (the day sum of the trades): +1.324 % here is the same E5 maker line as round 17d.

## What the data say
| book (maker, 5 bars) | mean day [90 % CI] | folds > 0 |
|---|---|---|
| E5 (model sizing, as adopted) | +1.324 % [+0.492, +2.171] | 7/7 |
| E5_sd (realized-sd sizing) | +1.919 % [+0.745, +3.121] | 7/7 |
| r1, past 1-bar return | -0.764 % [-1.383, -0.137] | 1/7 |
| r6, past 1-day return | -1.293 % [-2.309, -0.283] | 4/7 |
| r30, past 5-day return | -0.411 % [-1.463, +0.564] | 3/7 |
| asym, last-bar asymmetry | -0.231 % [-0.789, +0.375] | 2/7 |
| vol30, realized sd | -0.463 % [-2.179, +1.252] | 3/7 |

- **Best rule (asym):** -12 % of E5_sd. The first test (>= 70 %) is far from met.
- **Spanning test:** E5's alpha on the five rule books is +1.481 % a day [+0.656, +2.339], 112 % of its mean, with
  R^2 0.024. With realized-sd sizing it is +2.103 % [+0.866, +3.285]. The second test is not met either: the CI is
  above 0.
- **Verdict: not exposed by the pre-registered test.** The rule books explain about 2 % of E5's day variance.

## Where it is right and where it fails
- **No decay over the folds:**
  - E5's slope is -0.046 % a day per fold, t -0.25;
  - folds 0-2 (2023-01 to 2024-06) average +1.10 %, and folds 4-6 (2024-12 to 2026-06) average +0.89 %.
  - Fold 3 (2024-06 to 2024-12) is the outlier at +3.31 %. Without it the folds sit at +0.77 to +1.32 %.
- **Hours (counted for nothing):**
  - the funding settlement hours (00 / 08 / 16 UTC) hold 59 % of the P&L on 50 % of the trades;
  - 08 UTC alone is +0.255 % a trade against +0.06 to +0.16 % at the other hours.
  - A mild concentration, not a dependence: every hour is positive.

## Bias and limits
- **The margin leans to momentum but is not momentum.** Its rank correlation is +0.23 with the past day and +0.25
  with the past 5 days, and -0.16 with volatility. Yet those rules alone lose at the same cut. What earns is
  something the model adds to the momentum lean.
- **The rules picked their sign on VAL, and the signs flip between folds** (r30: - + + + + - -). A rule with a
  fixed, known sign would be what a crowd trades. These do not hold a sign, so they are not a stable public
  edge on these 23 coins at a 20 h hold.
- **What C1 does not cover:**
  - a flexible baseline on the same public inputs (a GBM or a linear model per fold on the 18 features), the
    stronger "known pattern" test. The models of the big desks are of that kind, not single rules;
  - maker fill adverse selection by year: 17c pooled it (96 % filled, about 0.02 % a trade lost to the misses);
  - capacity and market impact.
- One book at the top-1 / bottom-1 cut of 23 coins is noisy: rule CIs are wide.

## Found along the way (information)
- The decision head was trained on the absolute 5-bar move (payoff `relative: false`), while E5 is judged on the
  centred move. Part of what the head learns is the market's own direction, which the book does not trade. A
  `relative: true` decision arm is a one-change candidate.
- The payoff uses the 5th bar's close only: the path between entry and exit (drawdown inside the hold) is not in
  the loss.

## Next hypotheses
1. **C2, the stronger baseline (no NN training):** a GBM per fold on the 18 public input channels of the last bar,
   trained on the fold's train rows to rank the 5-bar relative move, then the same split book at maker. If it
   reaches >= 70 % of E5, the model's edge is reachable by an ordinary desk model, and capacity is the risk.
2. **The X1 arm (running):** inputs not taken from the candles, the natural defence against crowding.
3. **The relative decision arm:** payoff `relative: true`, judged like X1 against its own seed set.
