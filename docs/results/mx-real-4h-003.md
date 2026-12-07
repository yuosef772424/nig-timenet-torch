# Round 4 (H13 + H14) and the epoch probe on the real 4 h panel: the towers get the bars back, the decision head trades but buys volatility, and a slow transformer with EMA keeps its signal (a look, rule C5)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, round 4, written before R7-R9 ran. The epoch
probe (owner 2026-12-06: "the signal is there early and is lost over the epochs") was not pre-registered; it is a
look.

Runs:
- R7-R9: seed 0 at code cc1037a. Same fold, artifact (`/content/art1_path`, path labels K = 5), 100000 rows per
  split, 8 epochs, as round 3.
- Seed 1 at b5be90b. Its first try resumed seed 0's checkpoint of another commit and stopped with
  `ResumeMismatchError` (the job runs every seed in one process), so it was rerun alone. Its early stop came at 4
  epochs (best epoch 1).
- Outputs: `MyDrive/crypto/nig_timenet_runs/modular-rolling-r{7,8,9}-001/out` (seed 0) and `.../out_s1` (seed 1).
  The owner moved them to the shared folder from the first account.
- Epoch probe: `python -m tools.epoch_probe docs/jobs/probes/epoch-probe-p{1..4}.json --seed {0,1}` at b5be90b, fold 0, 12
  epochs, early stop off. VAL and TEST are read after every epoch, from the EMA copy when there is one. The
  per-epoch JSONs were on the first runtime's local disk and are lost with it; the numbers below are its printed lines.
- Fold 0: TRAIN to 2022-07-24, VAL 2022-07 .. 2023-01 (a falling market), TEST 2023-01-12 .. 2023-07-05 (a rising
  market), 23989 TEST rows.

## Round 4: pre-registered rules

| arm | seed | close / high / low rank IC | trade share (per day) | long share | net per trade, 5-bar hold | hit | win / loss | relative net per trade |
|---|---|---|---|---|---|---|---|---|
| R7 payoff + path (return units) | 0 | 0.065 / 0.48 / 0.53 | 0.027 (3.7) | 1.00 | +1.096 % | 0.53 | 1.49 | +0.149 % |
| R8 R7 + relative payoff | 0 | (= R7) | 0.003 (0.4) | 1.00 | +1.191 % | 0.56 | 1.19 | -0.089 % |
| R9 payoff only | 0 | (= R7) | 0.332 (45.8) | 0.91 | +0.097 % | 0.47 | 1.19 | -0.151 % |
| R7 | 1 | 0.051 / 0.42 / 0.46 | 0.179 (24.7) | 1.00 | +0.288 % | 0.48 | 1.26 | +0.015 % |
| R8 | 1 | (= R7) | 0.014 (1.9) | 1.00 | +1.387 % | 0.53 | 1.56 | +0.432 % |
| R9 | 1 | (= R7) | 0.436 (60.2) | 0.92 | +0.097 % | 0.48 | 1.17 | -0.079 % |

Always long over the same 5-bar hold: -0.010 % net per trade (hit 0.48). Round trip 0.0016. The three arms of one
seed have the same close / high / low: the decision branch does not reach the heads or the trunk, so the isolation
holds again in a real run.

- **H14 (the towers read the last bars): holds on both seeds.**
  - High / low are 0.48 / 0.53 and 0.42 / 0.46, against R5's 0.10 / 0.15 and R6's 0.47 / 0.52.
  - Close is 0.065 and 0.051, against R5's 0.042 and R6's 0.070. H15 is answered with it: the close comes back
  most of the way when the towers read the bars, so the 0.028 loss of R5 had the same cause.
- **H13 (the decision head trades, 1-30 % of rows, net above 0 on both seeds): holds for R7 only.**
  - R7 trades on 2.7 % and 17.9 % of rows, at +1.10 % and +0.29 % per trade.
  - R8 trades on 0.3 % of rows on seed 0, below the 1 % floor.
  - R9 trades on 43.6 % of rows on seed 1, above the 30 % ceiling.
  - But see the placebos below: the net is not skill.
- **The path term (R7 against R9): holds on both seeds** (+1.10 / +0.29 % against +0.10 / +0.10 % per trade). It
  makes the head selective (2.7 / 17.9 % of rows against 33 / 44 %).
- **Relative against absolute (R8 against R7, net per trade): holds on both seeds as written**, at +1.19 / +1.39 %
  against +1.10 / +0.29 %.
  - But R8 trades on only 0.3 / 1.4 % of rows.
  - Its relative book is mixed: -0.09 / +0.43 %.
  - The top-sigma placebo of the same size beats it on both seeds (absolute +2.51 / +1.69 %).

## Round 4: what the decision head learned (the placebos)
A long book that wins in a rising market must beat the books that need no skill. Same number of rows as the head's
longs, 5-bar hold, net; "relative" subtracts the timestamp mean of the 5-bar move (market-neutral):

| R7 seed 0 | net | hit | win / loss | relative net | relative hit |
|---|---|---|---|---|---|
| decision longs (644) | +1.096 % | 0.53 | 1.49 | +0.149 % | 0.42 |
| top predicted sigma | +1.353 % | 0.52 | 1.55 | +0.313 % | 0.42 |
| top \|asym\| | +1.188 % | 0.57 | 1.26 | +0.249 % | 0.42 |
| top 1-day return | +0.572 % | 0.47 | 1.43 | +0.071 % | 0.38 |
| bottom 1-day return | +0.905 % | 0.61 | 1.15 | +0.162 % | 0.45 |
| random rows | +0.025 % | 0.46 | 1.21 | -0.164 % | 0.40 |


- The head's longs have twice the mean sigma (0.035 against 0.017) and a mean 1-day return of +5.7 % (against
  +0.2 %). They concentrate on INJ, OP, APT and FIL.
- 46 % of the trading days win; the best 5 days hold 246 % of the total.
- R8's 61 longs: a mean 1-day return of +17 %; the high-volatility placebos make 2-3 times more.
- Seed 1 gives the same picture. The top-sigma placebo beats every head, absolute and relative:
  - R7: +0.27 % (relative +0.01 %) against +0.51 % (+0.09 %);
  - R8: +1.39 % (+0.43 %) against +1.69 % (+0.68 %);
  - R9: +0.13 % against +0.25 %.
  - R7's longs again sit on INJ, OP and APT. 44 % of its days win, and the best 5 days hold 547 % of the total.
- So the head learned "buy the volatile coin that has just risen": beta and momentum in a bull market. A placebo with
  no model does better, absolute and relative. Its relative book (hit 0.42, win / loss 1.5) has the shape the owner
  asked for, but a placebo with no model has the same shape.

## Earlier looks of this round (R6 frames, same fold)
- **Market direction:** the timestamp-mean 4 h move is not predictable from the market's 1-day return, the last bar
  or the last 5 days (|corr| <= 0.06, sign hit about 0.50). The model's mean mu does not predict it either.
- **Market-neutral book** (long the top, short the bottom 10-20 % by mu): about 0 gross, -0.15 to -0.30 % net at 4,
  12 and 24 h.
- **Deciles of mu:** the relative hit rises from 0.43 to 0.495 across the quintiles, but the spread is about 3 bp per
  4 h against a 16 bp round trip.
- **Range limits at the model's high / low:** they lose and do not beat a coin-median placebo.

## Epoch probe (owner's hypothesis)
TEST close rank IC per epoch (VAL in brackets at epoch 12):

| probe | recipe | seed | epochs 1-4 mean | peak (epoch) | epochs 9-12 mean | epoch 12 | mean step |
|---|---|---|---|---|---|---|---|
| P1 | gru d32, lr 3e-4 | 0 | 0.054 | 0.077 (6) | 0.070 | 0.066 (VAL 0.072) | 0.006 |
| P1 | | 1 | 0.059 | 0.077 (10) | 0.068 | 0.059 | 0.010 |
| P2 | transformer d128 x 4, lr 3e-4 | 0 | 0.068 | 0.073 (1) | 0.055 | 0.057 (VAL 0.066) | 0.009 |
| P2 | | 1 | 0.068 | 0.074 (4) | 0.053 | 0.052 (VAL 0.057) | 0.005 |
| P3 | gru, lr 1e-4 cosine, EMA 0.999 | 0 | 0.040 | 0.055 (12) | 0.054 | 0.055 (VAL 0.073) | 0.003 |
| P3 | | 1 | 0.032 | 0.068 (12) | 0.066 | 0.068 (VAL 0.079) | 0.004 |
| P4 | transformer d128 x 4, lr 1e-4 cosine, EMA | 0 | 0.071 | 0.074 (2) | 0.069 | 0.068 (VAL 0.073) | 0.002 |
| P4 | | 1 | 0.064 | 0.069 (7) | 0.066 | 0.065 (VAL 0.067) | 0.002 |

- **The hypothesis holds for the fast large transformer (P2).** Its IC is highest at epochs 1-4 on both seeds and
  falls by 0.015 by epochs 9-12. VAL falls with it (0.081 to 0.066, 0.073 to 0.057), so selection on VAL would
  keep an early epoch; what later epochs add is fit to TRAIN, not signal.
- **It does not hold for the small gru (P1):** it rises to about 0.07 by epoch 3 and stays there, noisily.
- **Slow learning + EMA keeps the signal (P3, P4).** P4, the same large transformer as P2 at lr 1e-4 with cosine
  decay and EMA 0.999, starts high (0.067 / 0.063) and holds 0.065-0.070 to epoch 12, with the smallest step between
  epochs (0.002, against 0.005-0.010). It is the best and steadiest of the four: the owner's view that the transformer
  is good when trained gently is supported on this fold.
- **The lean is what moves the books, not the ranking.** The long share of mu swings by epoch in P1 and P2 (0.27 to
  0.82), and the top 1 % book's long share follows it (0.00 to 1.00); its net follows the sign of the lean in a
  rising market. P4's long share stays between 0.40 and 0.61. The per-timestamp correlation of mean mu with the
  market's move ("lean corr") is +0.01 to +0.09 in every probe: no probe learned the market's direction at any epoch.
- **The tails of mu are wrong relative to the market.** The relative top 1 % book over 5 bars is negative in every
  probe and epoch (P4 -0.45 to -1.5 % net, the gru -0.7 to -2.1 %): the IC lives in the middle of the distribution,
  and the most extreme predictions run against the next 20 h.

## What the model learned
- The trunk (difficulty) plus the last 4 bars give the towers what the plain model had: high / low and most of the
  close come back (H14).
- The decision head learned to buy volatile coins after a rise, which paid in the rising TEST market.
- Across epochs, the ranking (IC) is learned in the first epochs. What keeps moving is the lean (the mean of mu),
  which has no relation to the market's next move.

## Where it is right and where it fails
- Right: the middle of the cross-sectional ranking (IC 0.065-0.074), stable for P4.
- Fails: the tails (relative top 1 % negative), the market level (lean corr about 0), and any book that is mostly
  long in this fold: it is judged by the bull market, not by skill.

## The samples it failed on
- The decision head's losing longs are the high-volatility coins on the days the rally stopped: 54 % of its trading
  days lose, and 5 days carry the whole result.
- The tails of mu: the rows with the largest |mu| lose relative to their timestamp in every probe.

## Bias
- Round 4 heads: long only (R7, R8) or 91 % long (R9), on high-volatility coins.
- The probes: the lean flips between epochs (P1, P2) and is steady for P4; none tracks the market.

## Selective use
- The head's own selection (R7, 2.7 % of rows) is beaten by the top-sigma and top-|asym| placebos of the same size,
  absolute and relative.
- The top 5 % / 1 % by |p_long - p_short| keep the long-volatility bet (long share 0.92-1.00).

## Why it failed
One named cause: **the decision loss rewards the absolute 5-bar move, and in this TEST period the largest absolute
move after cost is the volatile coins going up.** The cheapest way to it is to read sigma and the recent rise, not a
skill: a placebo on sigma alone does better. With a relative payoff (R8) the head almost stops trading (0.3 %): the
relative 20 h edge it can rank is about 3 bp per 4 h (the deciles), far below the round trip, so flat is again its
best answer. The bottleneck is the size of the cross-sectional edge against the cost, not the loss's scale (fixed by
H13) nor the towers' inputs (fixed by H14).

## Next hypotheses
- **H16 (the recipe that keeps the signal):** the P4 trunk (transformer d128 x 4, lr 1e-4 cosine, EMA 0.999) under
  the branched + `tail4` recipe. Read: close IC at least P4's and steady by epoch; the decision books against the
  placebos.
- **H17 (judge against placebos):** a decision book counts only if it beats the top-sigma, top-|asym| and random
  books of the same size, absolute and relative, on both seeds. Make it a reading tool, not a script.
- **H18 (the tails):** shrink mu toward the timestamp median before the top-k books, or select by the middle quantile
  rank of a calibrated score. The tails are wrong in every probe.
- **H19 (cost):** the edge is about 3 bp per 4 h. Longer holds (24-72 h) that keep the ranking, or maker fees (about
  2 bp a side), change the arithmetic more than any model change. This is the owner's decision: taker or maker.
- **H20 (the market):** a dedicated market branch with its own target (the timestamp mean move), read across folds
  with falling and rising markets. On this fold the market's direction is not predictable from the inputs.
- The 7-fold walk-forward stays the test that decides. One fold is one market period, and every long book here was
  judged in a bull market.
