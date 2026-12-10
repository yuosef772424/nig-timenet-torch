# XE: regime experts in our model lower the drawdown (Calmar 1.41 against s8x4's 1.14) but miss the mean by 0.010 % a day: fails narrowly

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round XE" (2026-12-10 16:50 UTC, before it
trained).
Status: FINAL. The arm fails its rule.

Runs:
- `readers/run_roundxe.sh` from worktree `/content/mt4` (commit a1d70c1), on a T4.
  - It restarted from fold 0 at about 18:12 UTC on a new runtime (the previous one died after 20 of 28 fold-seeds).
  - It trained to 19:08.
- `modular-rolling-y365xes8-001` (seeds 0 / 1) and `-y365xes8b-001` (seeds 2 / 3): Y365s8 / Y365s8b plus presets
  `market` and `fixed3`. These add three experts routed by the tercile of the market's NATR_14 (edges fitted on TRAIN)
  and a shared expert, read by every tower, and trained by the trunk's own objective.
- Seed 0's worker exited 1 after its 7 folds, in `write_manifest` only: `device.json` was missing after the runtime
  change. Its folds are complete.
- Fold 0 / seed 1 was not visible on Drive at 19:16, so it was retrained alone at the same commit
  (`/content/xe_f0s1`) and copied in.
  - The 19:28 reading (four seeds, seven folds in every reader) equals the 19:09 one to every printed digit.
  - So the first reading already had all four seeds, and the retrained fold is identical (training is deterministic).
- Read as `xex4` (`logs_night/xex4_*`), by `c1d_sides.py` (`logs_roundxe/c1d_xex4_full.txt`), by `e5_rank.py`
  (`logs_roundxe/e5rank_xex4.txt`) and by `vol_tercile.py XEx4 -- s8x4`
  (`logs_roundxe/voltercile_xex4_full.txt`).

## Pre-registered rules
| rule (E5 maker, four seeds, per capital: combo) | XE | s8x4 | verdict |
|---|---|---|---|
| block CI > 0 | +0.156 % a day [+0.075, +0.270] | +0.166 % [+0.079, +0.266] | holds |
| >= 5 / 7 folds | 6/7 | 6/7 | holds |
| mean >= +0.166 % | +0.156 % | | **fails** (by 0.010) |
| Calmar >= 1.48 | 1.41 (maxDD 40.3 %) | 1.14 (maxDD 53.0 %) | **fails** (by 0.07) |

**Verdict: XE fails.** It is the closest miss of the s8 arms. Per capital, its drawdown is the lowest of them
(40.3 % against 53.0 %), and its worst month is the same (-15.4 % against -15.7 %).
- Volatility-targeted, V(E5): XE +0.170 % [+0.092, +0.283], Calmar 1.61; s8x4 +0.197 %, Calmar 1.47.
- Printed, counted for nothing: K10 taker +0.043 % (4/7, Calmar 0.14); E5 taker (ens scale) +0.010 %.

## What the model learned
- **The decision head is unchanged by the experts.** Its argmax shares are long 42.3 %, short 49.8 %, flat 7.9 %. Its
  margin's rank IC with the centred 5-bar move is -0.023, below 0 in 7 of 7 folds (s8x4: -0.019).
  - The margin still ranks the coins the wrong way. E5's profit comes from its split of the means, not from the
    head's ranking.
- **The book is a slightly smaller s8x4** (ens scale, maker):

  | leg | XE | s8x4 |
  |---|---|---|
  | both (rel) | +1.294 %, Calmar 1.28 | +1.378 %, Calmar 1.07 |
  | long (rel) | +0.944 % | +1.077 % |
  | short (rel) | +0.417 % | +0.397 % |
  | short (abs) | +0.137 % | +0.292 % |

## Where it is right and where it fails
By the market's trailing 14-day volatility tercile (the same edges for both, 0.986 % and 1.241 % mean |1-bar move|;
E5 maker, ens scale):

| tercile | XE | s8x4 | XE - s8x4 on the shared days |
|---|---|---|---|
| calm | **+2.539 %, 7/7 folds** | +2.337 %, 5/7 | **+0.202 %** (better on 0.53 of days) |
| middle | +1.431 %, 5/7 | +1.387 %, 5/7 | +0.044 % |
| volatile | +0.398 %, 3/7 | +0.426 %, 4/7 | -0.028 % |

- The experts add where the base model is already strong: the calm third, where XE is positive in every fold.
- In the volatile third, where both models earn least, they add nothing.

Per fold (E5 maker, ens scale):
- XE: +2.48 +0.52 +0.08 +2.95 -1.21 +2.29 +1.95
- s8x4: +1.66 +1.20 +0.33 +2.31 -1.71 +3.11 +2.74

XE's worst fold is smaller (-1.21 against -1.71), which is where the drawdown is saved. Its last two folds are weaker
(-0.82 and -0.79), which is where the mean is lost.

## The samples it failed on
- The volatile tercile: 390 days, +0.398 % a day, positive in 3 of 7 folds. It is the same weak third as s8x4's.
- The longs of folds 5 and 6 (late 2025 to mid 2026). There, s8x4's long tail trades earned more than XE's.

## Bias
- As s8x4: long-leaning on the profitable leg (long gross per trade +0.283 % against short +0.107 %), at a hit rate
  below one half.
- The routed experts follow the market's volatility, not the coin's. So in a volatile market they all route every coin
  of a timestamp to the same expert, and the expert cannot separate the coins.

## Selective use
Pre-registered conviction rules on TEST (maker, ens scale), XE against s8x4:
- C5 (>= 3 of 4 seeds agree): +1.022 %, 6/7, against +1.257 %, 6/7;
- K5: +0.620 %, 5/7, against +0.773 %, 5/7;
- K10: +0.436 %, 4/7, against +0.665 %, 5/7.

E5-rank (printed, counted for nothing): +1.472 % a day, 6/7, Calmar 1.56. It is better than XE's split E5 (Calmar 1.28).

## Why it failed
**One named cause, by the tercile reading: the experts are routed by a market-wide state, so they can change how the
model treats a whole timestamp, not how it ranks the coins within it.**
- The book earns from the cross-section (E5 ranks coins within a timestamp).
- A market-level router helps where one regime dominates a whole fold's calm days (calm tercile +0.20 %, 7/7).
- It cannot help on volatile days, where the separation between coins is what matters (-0.03 %).

The gain in drawdown is real but small. On these four seeds it is not worth the 0.010 % a day it costs in mean.

## Next hypotheses
1. **Route by the coin's own volatility tercile, not the market's** (one change to XE: `regime.channels` reads the
   coin's own NATR_14 relative to the timestamp's median). The experts then separate the coins of one timestamp,
   which is what E5 trades.
2. **Average XE's and s8x4's eight seeds (no training).** The two have similar books but different worst folds.
   - If their day correlation is well below 1, the eight-seed ensemble may keep XE's drawdown and s8x4's mean.
   - The test must be pre-registered with the 8-seed control: s8x4 plus four more seeds of s8.
3. **Not adopted, not dropped:** the experts do not hurt (the calm-third gain is the clearest positive effect of an
   architecture change in this round), so they stay a candidate for the 128-bar window if W128 passes.
