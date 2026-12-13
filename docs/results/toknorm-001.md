# TOKNORM: per-coin logret_std tokens leave the 80 k DeepSeek model where it was; its small, steady rank IC (in every normalisation) is the low-volatility effect, which a one-line rule ranks better

Pre-registration: `lab/README.md`, "TOKNORM" (written before the runs).
Status: FINAL. No candidate. COIN and TRAIL equal V3-SCALE within noise.

Runs: `lab/toknorm.sh` (`toklm_v3.py --width scaling --norm coin|trail`, seed 0, folds 0-6; logs
`$D/logs_lab/toknorm_{coin,trail}.txt`; weights and predictions `$D/lab_runs/toklm_v3_scale_{coin,trail}_seed0/`).
The owner asked for logret_std; pooled train standardisation leaves quantile tokens unchanged (a monotone map), so it
was applied per coin (COIN: each coin's TRAIN mean / std) and, the lead's arm, by the trailing 180-bar std (TRAIL).
The check after the rule: `lab/read_volcheck.py` on the saved predictions of four arms.

## Pre-registered rules
| arm | SR / day | folds > 0 | IC1 | IC5 (folds > 0) | test CE range |
|---|---|---|---|---|---|
| V3-SCALE (reference, toklm-001) | -0.002 | 3 / 7 | +0.020 | +0.037 (7 / 7) | 6.65-6.81 |
| TOKNORM-COIN | +0.003 | 4 / 7 | +0.015 | +0.030 (7 / 7) | 6.79-6.89 |
| TOKNORM-TRAIL | -0.041 | 2 / 7 | +0.018 | +0.035 (5 / 7) | 6.86-6.89 |
Printed, counted for nothing: the ranking by the expected z itself, IC5 -0.008..+0.030 (COIN) and -0.006..+0.001
(TRAIL); by the full expected return (COIN, the coin's train mean added) IC5 +0.012..+0.047, SR -0.120..+0.022.
Verdict: no candidate (bar 0.087).

## What the model learned
- **TRAIL removed the volatility, as expected:** its test loss is only 0.02-0.05 nats below uniform (V3-SCALE
  0.10-0.25), because the tokens no longer carry the volatility clustering. What is left in z has no cross-sectional
  direction: the z ranking's IC5 is within +-0.006 in every fold.
- **COIN kept most of it** (one std per coin for years leaves the calm and wild regimes of the same coin apart).
- **The positive IC5 of the small arms is the low-volatility effect.** On the saved predictions, pooled over folds 0-6
  (rank correlations inside each timestamp): the score against the coin's 42-bar volatility is -0.49 (V3-SCALE),
  -0.37 (COIN), -0.48 (TRAIL), -0.16 (V3, width 256); the 42-bar volatility alone has IC5 **-0.063** against the
  centred 5-bar return, so "rank the calm coins up" gives +0.063, more than any TOKLM arm.

## Where it is right and where it fails
Per fold IC5 (COIN / TRAIL): 0 +0.052 / +0.078, 1 +0.006 / +0.018, 2 +0.059 / +0.055, 3 +0.016 / +0.034,
4 +0.027 / -0.010, 5 +0.015 / +0.079, 6 +0.033 / -0.014. Book SR / day (COIN): +0.154, -0.122, -0.038, +0.017,
+0.027, +0.004, -0.095. The IC is real but thin and the k = 1 book does not monetise it in any arm.

## The samples it failed on
The extremes (as in TOKLM): the long-top / short-bottom book takes the calmest and the most volatile coin, and the
short leg on the most volatile coin is where a 5-bar book is most exposed to a squeeze (COIN shorts -0.018 % a trade).

## Bias
COIN's longs carry the sum (+3.13 of a sum near zero); the top momentum decile holds 19-27 % of the longs (not the
momentum bet). TRX, the calmest coin, is among the top-5 contributors in V3-SCALE, COIN and TRAIL, and was the first
coin of the lab's C1 / C2 profiles too (labf7-001).

## Selective use
Not tried: a rule on this would be fitted to folds 0-6.

## Why it failed
One named cause: **the return tokens of one coin carry its volatility, and the only cross-sectional signal a model
can get from that is "calm coins beat volatile ones" (the low-volatility effect), which it learns only partly.**
Normalising the tokens moves where the volatility sits (in the tokens or in the scale) but adds no direction.

## Next hypotheses
1. **LOWVOL:** the one-line rule (long the calmest, short the most volatile coin by vol42, or a vol-ranked book) as
   a lab baseline, and check how much of the lab's C1 / C2 edge (TRX first in their profiles) is this effect; judged
   on folds 0-6 now and on the sealed period after LABREFRESH (fold 7 is already read).
2. TOKCROSS stays the direct test of the cause named in toklm-001 (a sentence that holds the cross-section).
