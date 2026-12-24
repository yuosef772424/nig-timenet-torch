# ARCH: our network on the last day with 16 shared members is steadier and ranks better than MASTER, and earns no more on 2024-26. LEVEL

Pre-registration: `docs/audit/2026-12-24-arch/PREREGISTERED.md`. Full tables: `reading.txt` and `why.txt` there. The judged run was read once on 2026-12-24 22:30 UTC, all 192 quarters there.

Status: LEVEL, by the registered rule, for both finalists. The nine rules pass, but the net and the Sharpe of 2024-26 are under MASTER's, and BETTER needed both halves. The architecture does not beat MASTER yet.

## The numbers
Net in % a day of capital, 10 % a side, 0.08 % a side and funding charged, mean of four seeds. Ours: seeds 10 to 13, which chose nothing. CI90 for a net, CI95 for a change.

| | MASTER | **`many` (decides)** | `last_centre` | `base` (LONGTRAIN's tower) |
|---|---|---|---|---|
| net, four years | +0.053 | **+0.058** [0.027, 0.088] | +0.050 [0.021, 0.078] | +0.041 [0.013, 0.069] |
| net, 2022-24 (chose the arms) | +0.041 | +0.073 | +0.062 | +0.039 |
| net, 2024-26 (never read before for these arms) | **+0.064** | **+0.042** [-0.004, 0.086] | +0.036 [-0.007, 0.079] | +0.043 [-0.002, 0.087] |
| Sharpe, four years / 2024-26 | 1.51 / 1.66 | 1.61 / 1.05 | 1.41 / 0.95 | 1.22 / 1.12 |
| max DD | 12.3 % | 16.5 % | 11.8 % | 12.1 % |
| rank IC, four years / 2024-26 | 0.063 / 0.072 | 0.071 / 0.087 | 0.069 / 0.082 | 0.056 / 0.060 |
| single seeds, least to most | 0.046 to 0.054 | 0.052 to 0.063 | 0.043 to 0.060 | 0.042 to 0.056 |
| jump part, 2024-26 | -0.014 | -0.038 | -0.034 | -0.003 |

- `many` less MASTER: +0.005 over four years, CI95 [-0.024, 0.033]; -0.022 on 2024-26 [-0.059, 0.014]. Neither is off 0.
- `many` less `base` was not registered for this stage: +0.017 over four years, all of it on 2022-24, the half that chose it.

## What the model learned
- The order of the coins. The rank IC of 2024-26 is 0.087 against MASTER's 0.072 and `base`'s 0.060, and it is higher among the low, the middle and the high volatility third alike.
- One day of input is enough for that: 58 thousand weights on the last day do better than 656 thousand on eight days, and the members on all eight days (`many_days`) did worse on 2022-24.
- Sixteen members that share their matrices take most of the luck out of a training: the worst of eight single seeds of `many` on 2022-24 earned +0.058, the best of eight of `base` +0.052.

## Where it is right and where it fails
- By half: +0.032 a day above MASTER on 2022-24, 0.022 under it on 2024-26.
- By quarter: 2025Q1 (0.6 % against 7.6 %), 2025Q2 (2.5 against 8.7) and 2026Q1 (6.7 against 14.1) lose it; 2024Q4 and 2025Q3 are better. 2025Q4 costs every model about 10 %.
- By the market's day on 2024-26: better than MASTER when the market falls (-0.005 against -0.037), worse on flat days (+0.020 against +0.084) and on rising ones (+0.113 against +0.145).
- By leg: long +0.042 over the basket against +0.039, short +0.059 against +0.070. The short leg pays 0.075 a day for coins that jump up, MASTER 0.057, and the long leg holds fewer of them (0.030 against 0.039).

## The samples it failed on
Coin-days of 2024-26 that cost `many` most against MASTER, in % of capital:

| day | coin | the coin's day | weight, `many` | weight, MASTER | cost |
|---|---|---|---|---|---|
| 2025-07-10 | OMNI | +147 % | 0 | +1.23 | -1.81 |
| 2026-04-01 | STO | +210 % | 0 | +0.75 | -1.57 |
| 2025-10-11 | ZEREBRO | +200 % | -0.78 | 0 | -1.56 |
| 2024-12-03 | TRX | +73 % | +0.95 | +2.68 | -1.26 |
| 2024-11-30 | REN | +48 % | -1.71 | +0.47 | -1.13 |

The ten worst days take 17.5 % of capital and the whole gap is 17.7 %, so the gap hangs on a handful of jumps: MASTER may simply have been lucky in them.

### Without the worst 5 % and the best 5 % of trades (the owner's question, after the verdict)
A trade is one coin on one side, opened by one day's scores and held five days; each model loses its own 5 % at either end. `trim.txt`, `readers/trim.py`. Net in % a day:

| | MASTER | `many` | `last_centre` | `base` | `many` less MASTER, CI95 |
|---|---|---|---|---|---|
| four years, all trades | 0.053 | 0.058 | 0.050 | 0.041 | |
| four years, trimmed | 0.056 | **0.061** | 0.052 | 0.039 | +0.005 [-0.009, 0.019] |
| 2022-24, trimmed | 0.045 | **0.059** | 0.049 | 0.029 | +0.015 [-0.006, 0.034] |
| 2024-26, all trades | 0.064 | 0.042 | 0.036 | 0.043 | |
| 2024-26, trimmed | **0.068** | 0.064 | 0.056 | 0.051 | -0.004 [-0.024, 0.018] |

Four fifths of `many`'s gap to MASTER on 2024-26 sits in the extreme trades (0.022 becomes 0.004). In the ordinary nine tenths the two are level, and `many` has 15 of 16 quarters above 0 against 13. No profit
here comes from a few lucky trades: every model keeps its net without them. The verdict stays LEVEL: the extreme trades are real money, and avoiding the bad ones is part of the job.

## Bias
It leans against volatility: the daily rank correlation of the score with the 60-day volatility is -0.32, MASTER -0.24, `base` -0.08. A coin about to rise more than 40 % in five days has the mean rank 0.444
(MASTER 0.471, `base` 0.489). On 2022-24 such days were 800 and the lean paid; on 2024-26 they were 1869 and it cost.

## Selective use
No selection rule was fitted. The book trades a fifth of the coins; `many` keeps +0.045 on the liquid half and +0.043 at 0.15 % a side.

## Why it failed
**Read but biased.** The signal is there (rank IC above MASTER's), and the book loses it by standing short of, or out of, the coins that jump. 2022-24 could not show this: the jump parts of all arms there lie
between -0.006 and +0.008, so the span that chose the arms was blind to what decided the verdict. LONGTRAIN saw the same pair (rank IC up, jump part down) in nets stopped early, and `many` has a tenth of the weights at
the same small learning rate, so it may only be undertrained.

## Next hypotheses
1. **MANYLR**: `many` with three times the learning rate. Refuted if the jump part of 2024-26 and the correlation with volatility do not move towards `base`.
2. **MANYVOL**: `many` whose score has no linear part in the day's volatility rank, inside the network. Refuted if the net is not above `many` on both halves.
3. **MANYTWO**: half of the members read the last day, half all eight. Refuted as 2.

2024-26 is read now, so a later arm that wins there wins on days that shaped it: only new days (a paper book) can prove an architecture.

## What was not kept
Only the scores were saved, on this session's disk and on the owner's Kaggle machine, neither of which lasts. `lab/arch/arch_prep.py` and `lab/arch/arch_train.py` make them again in about 20 minutes on two T4.
