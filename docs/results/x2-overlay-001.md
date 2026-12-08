# X2: the TOP_LS overlay weakens the adopted E5 book; crowding and E5's momentum tails pull against each other

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round X2" (written before it ran, commit
c3d2eda).
Status: FINAL. X2 fails on Y365.

Run: `readers/x2_overlay.py` from `readers/run_roundr1.sh` on Colab from 23:10 UTC. Output:
`logs_roundr1/x2_{y365,s8x4}.txt`. TOP_LS comes from `screen_x1.py`'s panel, built on Colab from the same vision
files.

## Pre-registered rules
On Y365's four seeds (the adopted book), maker, ens scale:

| line | mean day [90 % CI] | folds > 0 | Calmar | gross / trade | trades |
|---|---|---|---|---|---|
| E5 | +1.324 % [+0.492, +2.171] | 7/7 | 1.77 | +0.191 % | 12 927 |
| X2 | +0.823 % [+0.090, +1.560] | 6/7 | **1.08** | +0.152 % | 7 918 |
| placebo (random drop to the same count, 200 draws) | median +0.811 % | | median 1.35, 90 % 1.79 | | |

- **The rules:**
  - X2's CI > 0, with 6/7 folds: holds;
  - Calmar >= E5's: 1.08 against 1.77, **fails**;
  - Calmar above 90 % of the placebos: X2 is above only 24 %, **fails**.
- **Verdict: X2 fails.** Dropping E5's trades against the crowd is worse than dropping them at random.

Printed, counted for nothing:
- On s8x4 the overlay helps a little: Calmar 1.27 against 1.07, gross +0.257 % against +0.226 %, above 78 % of the
  placebo Calmars and 99 % of the means.
- At taker both books lose on Y365: E5 -0.082 %, X2 -0.135 %, 1/7 and 2/7 folds.

## What the model learned
- **E5's longs sit in crowded-long coins more often than not.** X2 keeps 52-73 % of the trades per fold, and the
  trades it drops earn more than those it keeps.
- E5's margin leans to momentum (C1: rank corr +0.23 with the past day). Coins that rose are where top traders are
  long. So the contrarian rule removes E5's own winners.

## Where it is right and where it fails
- X2 loses most in folds 0-2 and 5 on Y365 (+0.42 against +0.93, +0.46 against +1.32, +0.43 against +1.04, -0.22
  against +0.77).
- It is ahead in folds 4 and 6 (+1.14 against +1.01, +1.15 against +0.88).
- **On s8x4 the drop helps:** s8x4's margin is noisier (stride 8), so its tails hold more noise for the filter to
  remove.

## The samples it failed on
The longs in the coins with the most top-trader long positioning: the momentum winners E5 holds.

## Bias
X2 keeps a filled long only on the less crowded half. With E5 leaning long in crowded coins, it cuts more longs than
shorts in the rising folds.

## Selective use
None adopted. The s8x4 gain does not carry to the adopted stride-1 model.

## Why it failed
**One named cause: TOP_LS's contrarian information and E5's edge are on opposite sides of the same coins.**
- TOP_LS predicts that crowded coins underperform on average, over the whole cross-section (its IC).
- E5 earns in the extreme momentum tail, where crowded coins keep going for 20 h.
- A filter of one by the other cuts the tail.

## Next hypotheses
1. **R1 (running):** the relative decision head may place TOP_LS where it helps the extremes, if the information
   is there.
2. **TOP_LS as its own book:** short the most crowded and long the least crowded, judged at maker against its own
   placebo. This tests the body IC of -0.026 directly, apart from E5. If it pays and has a low day correlation
   with E5, half and half is a diversifier.
