# ARCHCAUSE: on 2026-07 to 2026-11 the neutral score lost the most; the last day and the 16 members helped, and MASTER stays ahead

Pre-registration: `docs/audit/2026-12-25-archcause/PREREGISTERED.md`; tables: `reading.txt`, reader: `readers/cause.py` there. Read once on 2026-12-25 00:20 UTC, after the runner gave the scores of 2026Q2 back.

Status: LIKELY CAUSE, by the registered rule: the neutral score is the step with the largest loss (-0.082 a day, two thirds of the gap) and its CI95 [-0.175, 0.001] touches 0, so it is not SHOWN. Our network and its
training lose almost as much (-0.079, [-0.183, 0.044]).

Failure reading: not applicable (this round is itself the failure reading of `docs/results/arch3-001.md`; no arm was judged).

## The numbers
2026-07-01 to 2026-11-30, 153 days, open coins, net in % a day of capital after cost and funding, seeds 20 to 23 (MASTER 2 to 5), CI95.

| | MASTER | `base` | `many` | `many_vol` | MASTER less its volatility part |
|---|---|---|---|---|---|
| net | **+0.070** [-0.034, 0.188] | -0.010 [-0.109, 0.111] | +0.028 [-0.086, 0.136] | -0.054 [-0.160, 0.041] | +0.027 [-0.073, 0.133] |
| without the worst and best 5 % of trades | **+0.084** | +0.011 | +0.068 | -0.037 | -0.000 |
| rank IC | 0.081 | 0.044 | **0.102** | 0.028 | 0.027 |
| jump part | -0.041 | -0.031 | -0.059 | -0.005 | +0.010 |
| correlation with volatility | -0.37 | -0.12 | -0.46 | +0.01 | -0.04 |
| single seeds | 0.063 to 0.069 | -0.014 to 0.005 | 0.019 to 0.037 | -0.050 to -0.026 | |

| step | change | CI95 |
|---|---|---|
| 1 our network and its training (`base` less MASTER) | -0.079 | [-0.183, 0.044] |
| 2 the last day and 16 members (`many` less `base`) | +0.038 | [-0.086, 0.131] |
| 3 the neutral score (`many_vol` less `many`) | -0.082 | [-0.175, 0.001] |
| MASTER's own neutral score, beside | -0.043 | [-0.131, 0.042] |

## What it says
1. **The cure was wrong.** Taking the lean against volatility out did stop the losses to jumps (jump part -0.059 to -0.005), and it threw away more than it saved: in these months the lean itself paid. The same
   treatment costs MASTER too. ARCH had read the lean as a bias because 2024-26 punished it; it pays in some periods and costs in others, and two years were too few to tell.
2. **`many` is a better base than `base`.** It was above it on the four years with fresh seeds (+0.058 against +0.041) and again here, with the higher rank IC both times. Neither change is off 0.
3. **`many` still does not beat MASTER**, and the pattern of 2024-26 repeats: a higher rank IC (0.102 against 0.081), a larger loss to jumps (-0.059 against -0.041), less profit. Without the extreme trades most of
   the gap closes (0.068 against 0.084).
4. The choice by 2024-26 made the model worse on days it had not seen. Choosing arms on the same four years again would do it again.

## Next hypotheses
1. **MANYMASTER**: half MASTER, half `many`. Their errors differ in part, and neither needs a further choice. Only new days can judge it.
2. **JUMPSIZE**: keep the lean and make single shorts smaller where a jump would hurt the most, instead of removing the lean from every score. The measure must be fixed before any profit is read.

These 153 days are now spent for our arms.
