# The exam of MASTERENS: on coins it never saw it keeps a fifth of its profit. UNDECIDED, no claim

Pre-registration: `docs/audit/2026-12-22-masterens/PREREGISTERED.md`, amendment 1, agreed by the owner on 2026-12-23 before anything sealed was fetched. Read once on
2026-12-23 20:53 UTC by `lab/xs/xs_exam.py`, after a check that the saved weights give back all 64 saved quarters, and a rehearsal at full size on a made-up market.

Status: UNDECIDED by the registered rule. The sealed coins and the days up to 2026-11-30 are spent.

## The registered numbers
Net in % a day of capital, 0.08 % a side and funding charged.

| | net | CI90 | Sharpe | max DD % | quarters above 0 |
|---|---|---|---|---|---|
| (a) 183 sealed coins, four years, 20 % a side | **+0.010** | **-0.017, 0.038** | 0.30 | 15.8 | 9 / 16 |
| (a) 2022-24 | -0.000 | -0.032, 0.033 | -0.02 | 15.8 | 6 / 8 |
| (a) 2024-26 | +0.020 | -0.023, 0.062 | 0.55 | 14.3 | 3 / 8 |
| (a) at 0.15 % a side | -0.005 | -0.032, 0.023 | -0.15 | 22.1 | 8 / 16 |
| (b) open coins, 2026-07-01 .. 2026-11-30, 10 % a side | **+0.059** | -0.023, 0.159 | 1.54 | 7.0 | 2 / 2 |

PASS needed (a) above 0 with its CI above 0, and (b) above 0. FAIL needed (a) at or below 0. Single seeds: (a) +0.001 to +0.018, (b) +0.067 to +0.078. References on (a):
CARRY +0.031, MOM30 -0.011, LOWVOL -0.016, REV5 -0.043; on (b) MOM30 earned +0.220, so (b) was a good time for following the trend.

**The lead's reading:** +0.010 is not what step 1 promised. Of 60 random sets of open coins of the same size (`readers/exam_why.py`), the same book earns +0.037 on
average and +0.018 at the lowest; the sealed coins are below all of them. The registered word is "undecided", but the profit of step 1 must not be used as an estimate.

## What the model learned
A ranking that holds on unseen coins: rank IC 0.052 on the sealed ones against 0.063 on the open ones, and a mean five-day return over the basket that rises from -0.59 %
in the lowest tenth to +0.15 % in the highest (open: -0.64 to +0.46).

## Where it is right and where it fails
The short leg earns the same on unseen coins, before cost: +0.036 a day against +0.026 on the open ones. **The long leg earns nothing: +0.001 against +0.040.** The model
knows which coins to avoid; what it buys among unseen coins is no better than the basket.

## The samples it failed on
2023Q3 (-12.7 %) and 2022Q3 (-10.0 %). The largest losers are coins that jumped: TRB -10.6, YFI -7.8, XEM -5.9, ICX -5.9 (sums of % of capital).

## Bias
The sealed coins are younger (median age 537 days against 772) and trade less (mean turnover rank 0.43 against 0.53). Whether this or their being unseen in training explains
the gap is not known: the open coins were unseen in time only, the sealed ones in time and by name.

## Selective use
At 10 % a side the sealed coins earn +0.002, so taking only the strongest picks does not help. No other selection was tried.

## Why it failed
Not settled. Two causes fit: (1) part of the profit of step 1 belongs to the coins of the training set, or to luck in choosing MASTER on these years; (2) the sealed coins
are another kind of coin. (1) can be tested without any sealed data: HOLDCOIN below.

## Next hypotheses
- PAPER: the frozen model on days that have not happened, `docs/audit/2026-12-23-master-paper/PREREGISTERED.md`. The only judge left.
- HOLDCOIN: train MASTER without a random fifth of the open coins and score them. If their long leg vanishes as well, every earlier result on open coins is too high.
- SHORTLEG: the short leg against the basket, as it is the part that held on unseen coins. It is chosen after looking, so it needs new days.
