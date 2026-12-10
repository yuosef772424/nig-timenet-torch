# R2: the median-centred decision payoff ranks coins the right way for the first time (margin IC +0.032, 7/7 folds) but goes long on everything, and fails the book rule

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round R2" (2026-12-09 00:35 UTC, before it
trained).
Status: FINAL. The arm fails its rule.

Runs:
- `readers/run_roundr2.sh` on a T4 from 00:15 UTC (2026-12-09). The runtime stopped at about 00:41 after folds 0-3.
- Resumed 2026-12-10 15:05-15:41 UTC on a new runtime, from the same code (commit 68ff7b8, worktree `/content/mt68`),
  by `/content/r2_resume.sh` (see the handoff). The rolling job skipped the finished folds.
- `modular-rolling-y365r2s8-001` (seeds 0 / 1) and `-y365r2s8b-001` (seeds 2 / 3): R1's jobs with
  `decision_options.payoff.relative: "median"`, nothing else changed.
- Read as `r2x4` (`logs_night/r2x4_*`) and by `c1d_sides.py` (`logs_roundr2/c1d_r2x4.txt`).

## Pre-registered rules
| rule (E5 maker, four seeds, per capital: combo) | R2 | R1 | s8x4 | verdict |
|---|---|---|---|---|
| block CI > 0 | +0.138 % a day [+0.039, +0.262] | +0.162 % | +0.166 % | holds |
| >= 5 / 7 folds | 6/7 | 6/7 | 6/7 | holds |
| mean >= +0.166 % | +0.138 % | | | **fails** |
| Calmar >= 1.48 | 1.21 (maxDD 41.7 %) | 0.85 | 1.14 | **fails** |

**Verdict: R2 fails.** Its Calmar is above both R1's and s8x4's, but it does not reach the bar.

Printed, counted for nothing:
- the gap between the mean- and median-graded E5: +0.775 against +2.438 % (ens scale). They do not agree within
  20 %; the reason is below;
- K10 at taker: +0.379 %, 5/7 (s8x4 +0.360 %, 4/7);
- E5 at taker: -0.168 %, 2/7.

## What the model learned
- **The margin ranks the coins the right way, for the first time.** Its rank IC with the centred 5-bar move:

  | model | per fold | mean | folds > 0 |
  |---|---|---|---|
  | R2 | +0.038 +0.008 +0.042 +0.027 +0.020 +0.041 +0.050 | **+0.032** | 7/7 |
  | Y365 | | -0.005 | |
  | s8x4 | | -0.019 | |
  | R1 | | -0.034 | |

  The margin's middle no longer ranks the wrong way.
- **It goes long on everything.** The argmax shares are long 98.5 %, short 0.0 %, flat 1.5 %. E5's split rule needs
  m < 0 for a short, so it found only 177 shorts in seven folds (7273 longs).

## Where it is right and where it fails
E5 maker (ens scale) per fold: +0.99 -0.49 +2.12 +0.84 +0.55 +0.71 +0.72.
- Fold 4 (2025-H1), where R1 and s8x4 lost, is positive (+0.55).
- Fold 1 (2023-H2) is the negative fold.
- The worst month in the per-trade account is 2024-11.
- Gross per trade is +0.218 % (s8x4 +0.226 %) on fewer trades: 7450 against 12332.

## The samples it failed on
- The short leg barely exists (177 trades, -0.098 % gross).
- The long leg carries the book: +0.794 % a day, 6/7.
- At taker the long leg loses (-0.133 %, 2/7): its gross per trade, +0.226 %, is below what a taker round trip of a
  5-bar hold needs with these sizes.

## Bias
- **The median-centred label is not zero-mean.** Crypto 5-bar moves are right-skewed, so the timestamp mean sits
  above its median (|gap| median 0.241 %, C1d). Every coin's label is then, on average, shifted up by the gap.
- The head's cheapest fit is a constant long: going long pays the skew premium on every row.
- Against the median, R2's longs earn +2.438 % a day (Calmar 4.71). Against the equal-weight basket, which is the
  tradable hedge, they earn +0.775 %. The difference is the skew premium, and no tradable hedge pays it.

## Selective use
What the pre-registered conviction rules keep on TEST (maker, ens scale):
- K5 (|margin| above its trailing 30-day median): +0.783 %, 6/7;
- C5 (>= 3 of 4 seeds agree): +0.320 %, 5/7.

Neither uses the margin's positive IC across the whole cross-section. The split rule needs a sign that the margin no
longer has.

## Why it failed
**One named cause: the median centre leaves the label's mean positive, so the head learns "always long" from the
skew.**
- The book is judged against the mean (the basket hedge), where that constant earns nothing.
- What the head learned beyond the constant, the ranking (IC +0.032, 7/7), is the best ranking any decision head has
  shown. The sign rule of E5 cannot use it.

## Next hypotheses
1. **E5-rank on R2 (no training):** long the top 2.5 % and short the bottom 2.5 % of R2's margin per timestamp,
   whatever its sign. This uses the positive IC and removes the constant. It must be pre-registered before it is read,
   with the rule of R2 against s8x4.
2. **R3: a zero-mean robust label:** clip the centred move at k x MAD around the median, then subtract the mean of the
   clipped values. Single coins are bounded, as the owner asked, and there is no constant for the head to learn.
   - One change against R2: `relative: "median"` with `clip_mad: 3` and a de-mean step. The de-mean step is new code.
3. **A rank payoff:** each coin's move replaced by its centred rank in the timestamp, which is zero-mean and bounded
   by construction. This is the strongest form of "one coin does not move the others".

## Round R2r: E5 without the sign rule (pre-registered 2026-12-10 16:00 UTC, before it was computed)
`readers/e5_rank.py` → `logs_roundr2/e5rank_{r2x4,s8x4,y365,r1x4}.txt`; ens scale, maker.

| book | %/day [90 %] | folds > 0 | Calmar | gross / trade |
|---|---|---|---|---|
| **E5-rank on R2** | +1.067 [+0.139, +2.021] | 6/7 | 1.05 | +0.163 % |
| rule | >= +1.378 | >= 5/7 | >= 1.39 | |

**Verdict: R2r fails** (the mean and the Calmar are below the bar).
- R2's rank short leg wins often but small: hit 0.58, gross +0.100 %, +0.273 % a day, 4/7.
- Its long leg is the split's long leg (+0.794 %).
- The margin's positive IC lives in the middle of the cross-section. The extremes, where a 2.5 % book trades, are
  no better than s8x4's.

Printed, counted for nothing: the rank book on the other models.

| model | rank both | Calmar | rank long Calmar |
|---|---|---|---|
| s8x4 | +1.677 %, 5/7 | 1.22 (split 1.07) | 1.50 |
| Y365 | +1.350 %, 7/7 | 1.49 (split 1.77) | 2.10 (as the split long) |
| R1 | | identical to its split | |

**Across every model the long leg is the edge.** At maker the short leg adds return but more drawdown, and at taker
it loses everywhere. This repeats C1d.
