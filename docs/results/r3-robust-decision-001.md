# R3: the robust relative payoff gives the best coin ranking yet (margin IC +0.054, 7/7) and loses the book: the clip hid the tails, and E5 trades only the tails

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round R3" (2026-12-10 16:20 UTC, before it
trained) and "Round R3t" (17:15 UTC, after the combo was read, before the tail reading ran).
Status: FINAL. The arm fails its rule; R3t's hypothesis holds.

Runs:
- `readers/run_roundr3.sh` from worktree `/content/mt3` (commit 38a91a9), on a T4.
  - Started 2026-12-10 15:46 UTC.
  - The runtime stopped about 16:17.
  - Resumed 16:28 on a new runtime, from the same commit; the rolling job skipped the finished folds.
  - Trained to 17:04, read at 17:05.
- `modular-rolling-y365r3s8-001` (seeds 0 / 1) and `-y365r3s8b-001` (seeds 2 / 3): R2's jobs with
  `decision_options.payoff.relative: "robust"`, nothing else changed. The payoff is:
  - the 5-bar move minus the timestamp median;
  - clipped at 3 x the median |centred move|;
  - minus the mean of the clipped values.
- Read as `r3x4` (`logs_night/r3x4_*`), by `c1d_sides.py` (`logs_roundr3/c1d_r3x4.txt`), by `e5_rank.py`
  (`logs_roundr3/e5rank_r3x4.txt`) and by `r3_tails.py` (`logs_roundr3/r3_tails.txt`).

## Pre-registered rules
| rule (E5 maker, four seeds, per capital: combo) | R3 | R2 | R1 | s8x4 | verdict |
|---|---|---|---|---|---|
| block CI > 0 | +0.010 % a day [-0.092, +0.135] | +0.138 % | +0.162 % | +0.166 % | **fails** |
| >= 5 / 7 folds | 5/7 | 6/7 | 6/7 | 6/7 | holds |
| mean >= +0.166 % | +0.010 % | | | | **fails** |
| Calmar >= 1.48 | 0.06 (maxDD 60.5 %) | 1.21 | 0.85 | 1.14 | **fails** |

**Verdict: R3 fails**, by far. It is the weakest relative arm on the book.

Printed, counted for nothing:
- E5 at taker: -1.790 %, 1/7 (ens scale);
- K10 at taker: -0.132 %, 3/7;
- E5-rank is identical to the split book: the margin's sign now splits the cross-section, so the top 2.5 % always
  has m > 0 and the bottom always m < 0 (1043 longs and 1043 shorts per fold).

## What the model learned
- **The best ranking of any decision head.** The margin's rank IC with the centred 5-bar move:

  | model | per fold | mean | folds > 0 |
  |---|---|---|---|
  | **R3** | +0.045 +0.024 +0.079 +0.041 +0.050 +0.069 +0.066 | **+0.054** | 7/7 |
  | R2 | | +0.032 | 7/7 |
  | Y365 | | -0.005 | |
  | s8x4 | | -0.019 | |
  | R1 | | -0.034 | |

- **No constant.** The argmax shares are long 54.2 %, short 27.5 %, flat 18.3 %. The de-mean step removed R2's
  "always long".
- **It learned its label.** E5 graded on R3's own training label: +1.338 % a day [+0.551, +2.106], 7/7, Calmar 1.23.
  On the same label, s8x4 earns -0.092 %, 4/7.

## Where it is right and where it fails
Mean centred 5-bar move per margin bucket (four seeds, seven folds; the two ends are E5's pools, R3t):

| margin bucket | R3: centred move | R3: its label | s8x4: centred move | s8x4: R3's label |
|---|---|---|---|---|
| bottom 2.5 % (E5 shorts) | **+0.154 %** | -0.183 % | -0.107 % | -0.028 % |
| 2.5-10 % | +0.018 % | -0.169 % | -0.052 % | +0.010 % |
| 10-30 % | +0.008 % | -0.051 % | -0.025 % | +0.028 % |
| 30-70 % | -0.010 % | +0.018 % | -0.005 % | +0.029 % |
| 70-90 % | -0.033 % | +0.033 % | -0.010 % | -0.040 % |
| 90-97.5 % | -0.022 % | +0.062 % | +0.019 % | -0.098 % |
| top 2.5 % (E5 longs) | +0.071 % | +0.118 % | **+0.310 %** | -0.028 % |

- R3's margin orders its own label monotonically, from -0.183 % to +0.118 %.
- On the tradable centred move, the coins it ranks lowest **rise** (+0.154 %), and its short pool loses.
- s8x4 is the mirror image:
  - it orders nothing on R3's label;
  - its money is all in the right tail of the centred move (top 2.5 %: +0.310 %).

E5 maker, ens scale, per fold: -2.76 -1.10 +1.90 -0.33 +0.49 +0.44 +0.04.
- The first two folds (2023) carry the loss.
- The worst month in the per-trade account is 2024-11 (the post-election alt rally).

## The samples it failed on
Per leg of E5 on the centred move (R3t):

| leg | hit | mean win | mean loss | win / loss | trades with a clipped move | loss share from clipped moves |
|---|---|---|---|---|---|---|
| R3 long | 0.50 | +1.677 % | -1.542 % | 1.09 | 0.10 | 0.14 |
| **R3 short** | **0.57** | +2.545 % | **-3.737 %** | **0.68** | **0.35** | **0.80** |
| s8x4 long | 0.47 | +3.623 % | -2.553 % | 1.42 | 0.33 | 0.52 |
| s8x4 short | 0.55 | +1.319 % | -1.363 % | 0.97 | 0.10 | 0.36 |

- R3's shorts win more often than not.
- 35 % of them land on a move the label had clipped, and those moves make 80 % of the short leg's loss.
- They are the pumps: coins whose typical move is weak but whose right tail is fat.

## Bias
- **The clip removes the right tail from the label, and crypto's tradable move lives in that tail.**
- R3 learned which coins will drift down in a typical bar. In crypto these are the high-volatility coins: the same
  coins carry a fat right tail, and the clipped label does not charge for it.
- s8x4 learned the opposite bias: it buys tail moves and wins by size (w/l 1.42) at a hit rate below one half.

## Selective use
What the pre-registered conviction rules keep on TEST (maker, ens scale):
- K5: +0.197 %, 2/7;
- K10: +0.390 %, 4/7;
- C5: -0.250 %, 3/7.

No rule rescues it. Conviction picks the extreme margins, and those are where the tail hits.

## Why it failed
**One named cause, confirmed by R3t's pre-registered test (all three conditions hold): the 3-MAD clip taught the head
to ignore the tails, and E5 trades only the tails.**
- E5 graded on R3's label: +1.338 % > 0.
- E5 graded on the centred move: -0.188 % < 0.
- The short leg's loss share from clipped moves: 0.80 > 0.5.

What the owner asked for, "a target where some coins do not move the others", holds in the label. It holds in the
market only if the book's payoff is bounded the same way.

## Next hypotheses
1. **Bound the trade, not only the label (no training).** The rank in the body is real (7/7 on the clipped label).
   R3's book is then tradable only if a position's loss is capped near the label's clip. The test: R3's E5 with a
   stop at 3 x the timestamp's median |5-bar move|, checked bar by bar on the path (taker cost on the stop exit).
   - The bar: R3's rule against s8x4.
   - A pass would give a book whose loss per trade is bounded by construction.
2. **Two signals, two legs.** s8x4's edge is the right tail (its long pool +0.310 %), and R3's is the body. A book
   that takes s8x4's longs and hedges with R3's top-to-bottom spread needs no new training. It is a combination of
   two runs, so it must be pre-registered with its own placebo.
3. **Clip only the left tail for shorts.** An asymmetric label clips the downside at 3 MAD and keeps the upside. The
   head is then charged for the pumps it shorts. This is one change to R3 and needs a training round.
