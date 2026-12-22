# Round DIRECTW: the repaired model on about 197 coins a day. The best ranking of the trained models, and no profit. FAIL

Pre-registration: `docs/audit/2026-12-22-direct/PREREGISTERED_WIDE.md` (step 1, the known answers, is read there). 96 trainings on the owner's Colab T4,
2026-12-22 19:39 to 21:51 UTC, commit 9054394; reader `lab/direct/wide_read.py`; judged 2024-07-01 .. 2026-06-30, costs and funding charged.

Status: FINAL.

## Pre-registered rules
Validation rank IC, mean of the quarters: depth 0 0.0302, depth 1 0.0323, depth 2 0.0537, depth 4 0.0574. The limit is 0.0508, so **depth 2 is chosen**, as on the 23
coins and on the planted signals.

| depth 2 | seed 0 | seed 1 | seed 2 | ridge, same inputs | verdict |
|---|---|---|---|---|---|
| test rank IC | 0.066 | 0.076 | 0.071 | 0.052 | |
| 1. net, % a day [block CI90] | -0.020 [-0.067, 0.025] | -0.009 [-0.052, 0.033] | -0.016 [-0.062, 0.033] | -0.012 | **fails** |
| 2. quarters above 0 (6 of 8 asked) | 4 | 4 | 4 | 1 | **fails** |
| 3. Sharpe a year above every reference (MOM30 1.22) | -0.49 | -0.23 | -0.39 | -0.28 | **fails** |
| 4. beta below 0.10 | -0.007 | -0.007 | -0.006 | 0.007 | passes |
| 5. at 0.15 % a side | -0.035 | -0.023 | -0.030 | -0.025 | **fails** |

**RIDGEGATE:** the chosen depth beats the ridge's Sharpe on one seed of three, so no larger network is trained on these inputs. No depth has a net above 0 on any seed.

## What the model learned
The order of the typical coin, better than the ridge (0.066 to 0.076 against 0.052) and with seeds that agree (rank correlation 0.74 to 0.79).

## Where it is right and where it fails
Five-day return over the basket by decile, three seeds together (%):

| decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| median | -2.37 | -1.86 | -1.46 | -1.34 | -1.25 | -1.15 | -1.01 | -0.97 | -0.86 | -0.74 |
| mean | -0.21 | -0.07 | 0.32 | -0.13 | -0.12 | -0.02 | 0.00 | 0.07 | 0.23 | -0.07 |

The medians are in perfect order; the means are not in any order. MASTER seed 0 has a rank IC of 0.063, lower than this, and outer means of -0.94 and +0.84.

## The samples it failed on
2026Q2 (-10.8 to -21.1 %) and 2025Q4 (-9.1 to -12.2 %) on every seed. MASTER also lost in 2025Q4. Not read by coin.

## Bias
None to the market (beta -0.007).

## Selective use
The more liquid half does not pay either (-0.009 to -0.025 % a day). A tighter share was not read.

## Why it failed
**One named cause: the model ranks medians and the book is paid means.** This is now the fourth case (LGB, LOWVOL, the 23 coins, this one). The loss alone
is not shown to be the reason: LGB was trained with a squared error on the same span and did not pay either. What MASTER has and none of the others has is attention
between the coins of a day and a gate on the state of the market.

## Next hypotheses
1. **SQUEEZE** (open): a jump-risk model that only removes shorts; refuted if the net does not rise against removing the same number at random.
2. **MASTERENS**: the mean of several MASTER seeds, judged on a span not read before, and only if MASTER earns in 2022-24 (amendment 4 of XS1).
3. **XCOIN**: attention between coins in this model, everything else equal; the one part of MASTER that the failures lack. Only after 2.

## What was not verified
That attention between coins is why MASTER pays: it also has other inputs (Alpha158), another loss and another stop rule.
