# Round 5: the owner's label idea at maker cost (M1 / M2), one fold, two seeds: the ranking does not improve, but M2's decision head, kept to its strongest trades, makes money net of cost and beats random books on VAL and TEST (a look, rule C5)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, round 5, written before M1 / M2 ran.
Runs:
- Commit db02c7a, Colab T4 (second Google account), artifact `preprocessing_output_1` + path labels K = 5
  (`/content/art1_path`).
- Fold 0: TRAIN to 2022-07-24, VAL 2022-07 .. 2023-01 (falling, mean 5-bar move -0.17 %), TEST 2023-01-12 ..
  2023-07-05 (rising, +0.14 %). 100000 rows per split cap, 8 epochs, selection `val_rank_ic_min_reg`.
- Best epochs: M1 7/8 and 8/8, M2 6/8 and 6/8.
- Both arms use P4's trunk (transformer d128 x 4, lr 1e-4 cosine, EMA 0.999), branched + `tail4`, maker cost
  0.0002 per side (round trip 0.0004).
- Outputs: `MyDrive/crypto/nig_timenet_runs/modular-rolling-m{1,2}-001` (the shared folder); the readers are in
  its `scratch/` (`read_r5.py`, `sel_r5.py`, `val_r5.py`).

Every book: 5-bar hold (20 h), net of 0.0004 x the position size. "Risk-sized" = each position sized w = mean(s) / s,
with s = exp(the trunk's predicted log difficulty). "Relative" = the move minus its timestamp mean.

## Pre-registered rules

| | M1 seed 0 / 1 | M2 seed 0 / 1 |
|---|---|---|
| close rank IC vs the raw 4 h move | 0.058 / 0.047 | 0.050 / 0.039 |
| rank IC vs the relative risk-scaled 4 h move | 0.043 / 0.032 | 0.042 / 0.031 |
| mu book, top / bottom 10 % per timestamp, risk-sized, relative | -0.075 / -0.134 % | -0.026 / -0.105 % |
| best placebo of that book (predicted sigma or difficulty) | +0.057 / +0.013 % | +0.054 / +0.025 % |
| decision: trade share, long share | 0.026 / 0.022, 1.00 / 1.00 | 0.91 / 0.83, 0.42 / 0.47 |
| decision book, relative, risk-sized, all its trades | +0.162 / +0.084 % | -0.015 / -0.013 % |
| top-sigma long placebo of the same size (relative) | +0.256 / +0.262 % | -0.061 / -0.053 % |

- **The owner's label idea (M2's mu book above 0 and above every placebo): refuted.** M2's ranking is not better
  even on its own target (0.042 against M1's 0.043), and lower on the raw move. Every mu book loses after cost.
- **M2's decision (1-50 % of rows, above 0, above every placebo): refuted as stated.**
  - It trades on 83-91 % of rows, and its net is -0.01 % per trade.
  - But it is above every placebo of its size on both seeds: the first book of this study to be so.
- **M1's decision: as expected.** It is a long volatility bet (long share 1.00), beaten by the top-sigma placebo.

## Longer holds (the owner's suggestion)
The mu book (risk-sized, relative) loses at every hold from 4 h to 72 h on all four runs, and more with the hold
(-0.005 % at 4 h to -0.27 % at 72 h, M1 seed 0). The rank IC falls slowly with the hold (0.043 at 4 h to 0.034 at
72 h), but the win / loss ratio falls under 1. The top-sigma placebo gains with the hold: in this rising TEST market,
high-risk coins outperform over days.

## What the model learned
- **The ranking (mean branch):** the trunk under branched training (difficulty only) gives the transformer a lower
  close IC than joint training: 0.047-0.058 against P4's 0.065-0.074. Training on the relative risk-scaled label
  does not change what it ranks.
- **M2's decision head:** the relative, risk-sized payoff makes it trade almost every row with a balanced lean
  (long 0.42-0.47). Its margin p_long - p_short is nearly independent of mu (Spearman +0.04 to +0.06), so it learned
  something the mean head does not hold.

- **What M2's margin is made of (`scratch/what_m2.py`, TEST):**
  - Its within-timestamp Spearman is +0.54 / +0.57 with the coin's 1-day return, +0.33 / +0.35 with the predicted
    sigma and +0.14 / +0.16 with the last 4 h return. It is about 0 with mu and asym.
  - Over all rows it runs slightly AGAINST the next move (-0.03 with the relative 5-bar and 4 h move). Its edge lives
    only in its extremes, and the plain momentum placebo of the same size does not have it (about 0 %).
  - A timestamp holds about 23 coins, so the top 5 % per timestamp is about one coin per bar.
  - The book uses 23 coins. Its top 5 coins hold 41-42 % of it: XRP, TRX and XMR on both seeds.
  - **Without those 5 coins:** seed 0 keeps +0.107 % per trade, but seed 1 falls to -0.161 %. On seed 1 the edge is
    a few coins' story. Round 6's folds (other periods, other leading coins) decide whether it is more.
  - Both sides add: long +0.19 / +0.15 %, short +0.11 / +0.07 % per trade.

## Where it is right and where it fails
- **Right:** M2's decision margin, kept to its top rows per timestamp (`sel_r5.py`, `val_r5.py`, relative,
  risk-sized, per trade, net):

| top \|margin\| per timestamp | TEST seed 0 / 1 | VAL seed 0 / 1 | random, same size, TEST / VAL | top-risk long placebo, TEST / VAL |
|---|---|---|---|---|
| 1 % (about 6 a day) | +0.17 / +0.29 % | +0.20 / +0.24 % | +0.03 / -0.09 %, -0.13 / -0.09 % | +0.23 / +0.25 %, +0.11 / +0.15 % |
| 5 % | +0.15 / +0.12 % | +0.18 / +0.21 % | -0.08 / -0.01 %, -0.05 / +0.00 % | +0.16 / +0.13 %, +0.05 / +0.06 % |
| 10 % | +0.12 / +0.08 % | +0.17 / +0.19 % | -0.02 / -0.05 %, +0.05 / -0.09 % | +0.14 / +0.10 %, -0.05 / -0.05 % |

  - On VAL (falling) the book beats the top-risk placebo by 0.1-0.2 % per trade. On TEST (rising) it only matches
    it.
  - The book is spread over the days: 49-55 % winning days, and the best 5 days hold 50-150 % of the total, not
    several times it.
  - Unhedged, it keeps +0.06 to +0.17 % on VAL; on TEST it is about 0 (seed 0 / 1: -0.02 / -0.01 % at 5 %).
- **Fails:** the ranking of mu, at every hold; any book that does not select (M2's full decision book is -0.01 %).

## The samples it failed on
- On TEST the selective book's edge over random is about what the top-risk placebo makes. Its losers there are the
  short side of high-risk coins in the rally (long share 0.54-0.71: when the head is short a high-risk coin in a
  rising market, the relative move goes against it).
- The mu book's tails lose relative to the market at every hold (as in round 4).

## Bias
- M2's decision: balanced (long 0.42-0.47 over all rows, 0.53-0.71 in the selective book). It does not follow the
  market.
- M1's decision: long only.

## Selective use
The selection above (top 1-10 % per timestamp by |margin|) is the result of this round. It was found by looking at
TEST, so it is not evidence yet: round 6 fixes it (top 5 %) before reading new folds.

## Why it failed
One named cause, for the pre-registered failures: **the per-trade edge of any score of this model is a few basis
points per 20 h, the same size as the maker round trip, unless the trades are selected.** The full M2 book is about
+3 bp gross against a 4.6 bp risk-sized cost. The ranking of mu has the same size of edge, and its tails run against
it. Selecting the strongest decisions concentrates the edge to 10-30 bp per trade.

## Next hypotheses
- **H21 (round 6, pre-registered):** the fixed selective book of M2's recipe over the 7-fold walk-forward (W1), and
  the same with an absolute payoff (W2). The decisive test: several market regimes, both seeds.
- **H22 (read on TEST, `scratch/h22.py`): the edge is not only the risk tilt.**
  - The top 5 % book holds 43-50 % of its trades in the timestamp's highest-risk tercile.
  - Selecting the top 5 % |margin| inside each tercile (equal risk exposure) keeps +0.170 / +0.080 % per trade.
  - By tercile (low, mid, high): seed 0 +0.20 / +0.11 / +0.20 %, seed 1 +0.03 / +0.03 / +0.19 %.
  - Seed 0 has an edge at every risk level. Seed 1's lives mostly in the high-risk tercile.
- **H23:** the trunk. Branched training costs the transformer about 0.015 of close IC. A trunk trained by difficulty
  + rank (the trunk's own objective, still no branch gradient) may give the decision head a better h.
- The owner's label idea is not dead: it changed the decision head, not the mean head. A relative risk-sized payoff
  is what made the head learn a market-neutral margin.
