# OWNMSE: with MASTER's objective our model passes the nine rules for the first time, and still earns less than MASTER

Pre-registration: `docs/audit/2026-12-23-master-dev/PREREGISTERED.md`. Full tables: `docs/audit/2026-12-23-master-dev/reading_ownmse.txt`. Read once on 2026-12-24 00:06 UTC, all
48 quarters there. The only change from DIRECT158 is the loss: squared error on the day's z-scored raw five-day return, in the place of the NIG likelihood and the rank IC.

Status: cause SUPPORTED by the registered rule, by a hair on one half of it; the nine rules of step 1 pass. No claim that it earns.

## The numbers
Net and jump part in % a day of capital, 10 % a side, 0.08 % a side and funding charged; CI90 for a net, CI95 for a change.

| | DIRECT158 | **OWNMSE** | MASTER | OWNMSE less DIRECT158 |
|---|---|---|---|---|
| jump part, four years | -0.037 | **-0.020** | -0.006 | +0.017 [0.009, 0.026] |
| jump part, 2024-26 (needed above -0.037) | -0.061 | **-0.036** | -0.014 | +0.025 [0.011, 0.040] |
| net, four years | +0.020 | **+0.031** [0.002, 0.061] | +0.053 | +0.011 [-0.012, 0.036] |
| net, 2022-24 | +0.043 | +0.045 [0.011, 0.077] | +0.041 | +0.002 [-0.033, 0.039] |
| net, 2024-26 | -0.003 | +0.018 [-0.028, 0.062] | +0.064 | +0.021 [-0.013, 0.054] |

Sharpe 0.85, max DD 15.6 %, 12 of 16 quarters above 0, +0.014 at 0.15 % a side, +0.027 on the liquid half. Single seeds +0.031, +0.045, +0.015 (MASTER +0.046 to +0.054).

**The lead's reading:** the loss is a cause of the losses in jumping coins; that change is clear. That it raises the net is likely and not shown: the interval holds 0. The bar of
-0.037 was cleared by 0.001, so "half of the way to MASTER" is a fair summary, not "closed".

## What the model learned
The ranking is as good as MASTER's (rank IC 0.063 both; DIRECT158 0.066). The old loss ordered the coins slightly better and paid less: it was paid for order, not for size.

## Where it is right and where it fails
The long leg over the basket now equals MASTER's (+0.041 against +0.037 over four years, +0.040 against +0.041 on 2024-26). **The whole gap left is in the short leg:** +0.033
against +0.054, on 2024-26 +0.037 against +0.070.

## The samples it failed on
2025Q4 (-12.7 %; MASTER -10.3 %), 2025Q2 (-4.8 %; MASTER +8.7 %) and 2026Q2 (-2.1 %; MASTER +3.6 %). The losses are spread: the worst coin costs 3.0 % of capital in four years.

## Bias
It still ranks coins that are about to jump up too low: mean rank 0.42 on 2024-26, DIRECT158 0.40, MASTER 0.47. Half of its largest winners are large old coins (TRX, DOGE, ETH, BNB).

## Selective use
Not tried. The liquid half earns +0.027, about the same.

## Why it failed
It did not fail its rules; it falls short of MASTER. Named suspect: the length of training. The kept epoch is the first in 20 of 48 nets and the last allowed one (8) in 18. So
the choice jumps between a net that has hardly started and one that is cut off, which also fits the wide spread of the seeds. MASTER trains for up to 24 epochs.

## Next hypotheses
- LONGTRAIN: the same arm with up to 24 epochs and no first-epoch nets, everything else equal. About an hour on an L4 (this round took 25 minutes there).
- OWNPAPER: this model frozen as a paper book of its own beside MASTER, registered before its first day. These four years have been read for more than a dozen signals and cannot
  prove anything more.
