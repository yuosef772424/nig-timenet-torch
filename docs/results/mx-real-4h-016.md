# Rounds 17i / 17j: netting overlapping trades and the honest account curve — K survives, with a large drawdown

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 17i" (with its amendment) and
"Round 17j", each written before it ran.
Status: FINAL for 17i / 17j. No training (round 18 and Y365c are training alongside; their readings go to the next
note).

Runs:
- `readers/netted.py` (v2) and `readers/account.py` on Y365's four seeds (`modular-rolling-y365-001` seeds 0 / 1,
  `-y365b-001` seeds 2 / 3) and W2's four seeds (`-w2-001`, `-w2b-001`), CPU runtime, 2026-12-07 23:40-23:55 UTC.
- Outputs:
  - `MyDrive/crypto/nig_timenet_runs/logs_round17/netted_{y365,w2}.txt` and `account_{y365,w2}.txt`;
  - the day series `days_{y365,w2}.parquet`;
  - the discarded v1 run `netted_*_v1_discarded.txt`.

## Pre-registered rules
- **17i check:** the marked gross summed over all days equals the per-trade gross: **1.000 on every line**.
  - v1 failed this check: it rebalanced to a constant notional each bar, which lost 22 % of the 20-bar gross.
  - v1 was discarded before any verdict was read (the amendment).
- **17i rule:** netting changes the taker verdict if a book that fails per trade holds round 6's rule netted.
  **It changes none.**
- **17j rule:** K stays the candidate if Y365's K, marked and netted at taker, at 10 or 20 bars, keeps a
  block-bootstrap CI above 0 with at least 5 / 7 folds. **It holds; K stays the candidate.**

Day P&L in "units", the sum of the trades' sized notionals (as every earlier note). Netted = marked to market and
charged on the net flow. Block90 is the 10-day moving-block bootstrap:

| book, taker 0.0016 | per-trade, iid CI | netted, iid CI | netted, block90 | folds > 0 | verdict |
|---|---|---|---|---|---|
| Y365 E5 rel | -0.08 % (1/7) | +0.55 % [-0.36, +1.48] | [-0.25, +1.49] | 7/7 | fails (CI) |
| Y365 E10 rel | +0.35 % (4/7) | +0.55 % [-0.27, +1.35] | [-0.12, +1.35] | 4/7 | fails |
| Y365 E20 rel | +0.30 % (4/7) | +0.35 % | [-0.27, +1.11] | 4/7 | fails |
| W2 K10 rel | +0.24 % (6/7) | +0.27 % [-0.23, +0.83] | [-0.18, +0.79] | 6/7 | fails |
| W2 K20 rel | +0.15 % (3/7) | +0.15 % | [-0.25, +0.62] | 3/7 | fails |
| **Y365 K10 rel** | +0.57 % [+0.07, +1.05] | +0.59 % [+0.02, +1.17] | **[+0.12, +1.21]** | 6/7 | **holds** |
| **Y365 K20 rel** | +0.50 % [+0.11, +0.89] | +0.47 % [-0.07, +0.96] | **[+0.02, +1.03]** | 6/7 | **holds (barely)** |
| Y365 K10 abs | +0.96 % | +0.95 % | [+0.27, +1.72] | 6/7 | holds |
| Y365 K20 abs | +0.73 % | +0.67 % | [+0.04, +1.41] | 6/7 | holds |

The turnover of the netted book is 0.65 / 0.77 / 0.86 of the per-trade book at 5 / 10 / 20 bars (E), and 0.69 /
0.82 / 0.89 (K).

## What the model learned
- **The tails persist over bars.**
  - Netting removes 35 % of E's 5-bar turnover: a coin in the tail tends to stay there for several bars, so the
    book re-enters a position it already holds.
  - Netted, E5 at taker goes from -0.08 % (1/7) to +0.55 % (7/7). Its CI still crosses 0.
- **Longer holds overlap less.** At 10 and 20 bars netting saves only 14-23 % of the turnover. So the hold that makes
  the gross large (17e) also makes netting less useful.

## Where it is right and where it fails
- **What a unit means in capital:** the mean gross exposure of the coin legs is 9.7 units for E and 4.8 for K, the
  same at every hold. Divided by it, at 1x gross exposure of the coin legs (the relative book also holds its hedge),
  marked and netted:

  | book | day | year (simple) | max drawdown | worst month | months > 0 |
  |---|---|---|---|---|---|
  | Y365 E5 rel, maker (the adopted book) | +0.149 % | +54 % | **28 %** | -19 % (2024-09) | 67 % |
  | Y365 K10 rel, taker | +0.123 % | +45 % | **40 %** | -20 % (2026-04) | 52 % |
  | Y365 K20 rel, taker | +0.098 % | +36 % | **36 %** | -17 % (2024-01) | 62 % |
  | Y365 K10 abs, taker (no hedge) | +0.197 % | +72 % | **78 %** | -50 % (2025-02) | 57 % |

- K10 at taker loses fold 4 (2025-01 .. 06), as every book does. K20 loses fold 1 (2023-07 .. 2024-01). Their worst
  months are 2026-04 (K10) and 2024-01 (K20).

## The samples it failed on
- **K abs:** the unhedged book's worst month is 2025-02, a market-wide fall. Its long side carries it (17f) and is not
  hedged there.
- **E (both models):** the worst months are 2024-09 (Y365) and 2023-04 (W2), where the short tail ran against the
  book.

## Bias
- **The per-trade day series flatters.** It puts a k-bar trade's P&L on its entry day, which averages the trade over
  the hold.
  - Marked to market, the same P&L is noisier: the day Sharpe of K20 rel taker falls from 0.064 to 0.042.
  - The days are autocorrelated (positions are held across days). The block bootstrap is the honest CI for the
    marked series.
  - Note: it is also stratified by fold, which is why it can sit above the iid CI.
- **Long bias** in the abs book, as in 17f.

## Selective use
- K keeps half of E's trades and half its exposure. It holds at taker where E fails, by a small margin at 20 bars.
- The money question is the drawdown, not the CI:
  - At 1x coin-leg exposure, K10 rel's 40 % drawdown is close to a year of its return (45 %).
  - The adopted E5 maker book has a better return-to-drawdown ratio (54 % against 28 %).
  - A real account would run K at a fraction of 1x, or combine it with E.

## Why it failed
- Netting cannot rescue a book whose gross is near the cost: W2's K and Y365's E at 10 / 20 bars fail netted as well.
  - Netting saves 14-35 % of the turnover.
  - Netted, a taker round trip costs about 0.10-0.14 % a trade (0.16 % x the turnover ratio), not 0.16 %. The gross per
    trade has to clear that.
- That is the named cause: the base model's gross. 17h (Y365c) and round 18 (H10 / H20) test whether training raises
  it.

## Next hypotheses
1. **Proposed judged line from now on (a change of how books are judged, so it is named for the owner):** marked to
   market, netted, with the block-bootstrap CI, and drawdown and worst month on gross exposure. The per-trade line stays
   printed for comparison with the older notes. Round 18 and 17h are judged by their pre-registered (per-trade) rule,
   with this line printed next to it.
2. **Drawdown control (to pre-register):** the account's drawdown is the main risk of K.
   - A volatility target: scale the book by the inverse of its trailing 30-day marked P&L standard deviation.
   - A combination E5-maker + K10-taker at half each: the day correlation of the two is to be measured; if low, the
     combination's drawdown is below either alone.
3. **K's concentration (17f: no5 about 0)** needs a wider universe: Y365w on the prepared `wide365_4h_path5` artifact
   is the next training arm after round 18 and Y365c.

## Round 17k (pre-registered "Round 17k", `readers/combo.py`, `logs_round17/combo_{y365,w2}.txt`): drawdown control
Per capital (1x gross exposure of the coin legs), marked and netted, Y365's four seeds:

| book | day [block90] | folds > 0 | year | max DD | Calmar | worst month |
|---|---|---|---|---|---|---|
| E5 rel maker | +0.149 % [+0.069, +0.243] | 7/7 | +54 % | 27.8 % | 1.95 | -19.0 % |
| K10 rel taker | +0.123 % [+0.024, +0.252] | 6/7 | +45 % | 40.1 % | 1.12 | -19.6 % |
| M = half each | +0.136 % [+0.050, +0.244] | 7/7 | +50 % | 31.8 % | 1.56 | -14.0 % |
| **V(E5)** | +0.158 % [+0.083, +0.250] | 7/7 | +58 % | 27.9 % | **2.06** | -17.5 % |
| **V(K10)** | +0.126 % [+0.041, +0.230] | **7/7** | +46 % | **27.8 %** | **1.66** | **-11.6 %** |
| **V(M)** | +0.141 % [+0.068, +0.232] | 7/7 | +51 % | 26.2 % | **1.96** | -13.8 % |

- **M fails:** its Calmar (1.56) lies between its parts'. The day correlation of E5 maker and K10 taker is +0.78, as
  K's trades are a subset of E's, so mixing them diversifies little.
- **V holds:** the causal volatility target raises the Calmar of all three books, and their block CIs stay above 0.
  - On K10 it cuts the drawdown from 40 % to 28 % and the worst month from -20 % to -12 %. Its folds above 0 go from
    6 / 7 to 7 / 7.
  - On W2 (reference, not judged) it does the same: Calmar 0.90 -> 1.21 (E5), 0.33 -> 0.60 (K10).
- Reading: the losses come in clusters (high-volatility weeks). Scaling down after a noisy month removes part of them
  without removing the edge. This is a property of the account, not of the model: V applies to any book.
- **So the best account found so far is V(E5 maker)**, Calmar 2.06 (a year's return about twice its worst
  drawdown). K10 at taker, volatility-targeted, is the best taker book (Calmar 1.66) and the one to carry when maker
  fills are not available.
- Not verified:
  - The volatility target's leverage is capped at 2x, but its real cost of resizing is not charged. It changes the
    size once a day, a small turnover against the books'.
  - The expanding median s* starts from the first fold.

## Round 17l (pre-registered "Round 17l", `readers/dynamic.py`, `logs_round17/dynamic_{y365,w2}.txt`): hold while the model agrees
Per capital (/ mean gross exposure of the coin legs), held in units, marked; Y365's four-seed ensemble; rule at taker:
block CI > 0, >= 5 / 7, Calmar above K10 taker's 1.12:

| book | maker: day, Calmar | taker: day [block90] | folds | max DD | Calmar | hold (bars) | gross / notional | verdict |
|---|---|---|---|---|---|---|---|---|
| D0 (E entries, hold while the sign holds) | +0.072 %, 0.72 | +0.033 % [-0.019, +0.107] | 6/7 | 40.9 % | 0.29 | 17.8 | +0.260 % | fails |
| D20 (E entries, hold while in the outer 20 %) | +0.153 %, 2.03 | +0.084 % [+0.011, +0.181] | 7/7 | 31.5 % | 0.98 | 9.6 | +0.308 % | fails (Calmar) |
| DK0 (K entries, sign) | +0.072 %, 0.57 | +0.040 % [-0.025, +0.124] | 5/7 | 49.6 % | 0.29 | 22.0 | +0.310 % | fails |
| **DK20 (K entries, outer 20 %)** | **+0.224 %, 3.29** | **+0.163 % [+0.065, +0.276]** | **7/7** | 28.9 % | **2.05** | 10.4 | **+0.475 %** | **holds** |

- **DK20 is the new candidate.**
  - At taker cost its Calmar (2.05) is above every fixed-hold book at maker (E5 maker 1.95, 17k).
  - At maker it gives 3.29, with a 25 % drawdown and a worst month of -15 %.
  - Volatility-targeted at taker (V): Calmar 2.08, worst month -12 %.
  - Unhedged (abs) at taker: +0.202 % [+0.065, +0.329], 7 / 7, Calmar 1.48 (a 50 % drawdown).
- **W2, read the same way (a model that took no part in finding it; reference, not judged by the rule):**
  - DK20 rel at taker: +0.099 % [+0.008, +0.203], 6 / 7, Calmar 0.95.
  - At maker: +0.174 %, 7 / 7, Calmar 2.01.
  - W2's fixed-hold K failed at taker (17g); its DK20 holds the CI part of the rule.
- **Exposure:** DK20 holds 2.36 units on average, but its p95 is 2.15x the mean and its max 3.59x (D20: 1.82x /
  2.83x).
  - An account sized to the p95 exposure earns the "day" and "year" figures / 2.15. DK20 taker would be about
    +0.076 % a day (+28 % a year) with a 13 % max drawdown.
  - The Calmar does not change with the size.

## What the model learned (17l)
- **The exit matters as much as the entry.**
  - Holding while the coin stays in the outer fifth of the ranks keeps the trade about 10 bars, and exits it when the
    model's view fades. This is not a fixed time.
  - The gross per trade is the same as K10's (+0.475 % against +0.473 %, 17e), at about the same hold (10.4 bars).
  - The cost per unit of capital is about half. A held view is one trade, whatever number of K signals repeat it:
    - DK20: 1 391 trades on 2.36 units of mean exposure, about 590 a unit;
    - K10: 6 332 trades on 4.81 units, netted to 0.82, about 1 080 a unit.
  - So the same edge pays the cost once instead of about twice.
- **Holding until the sign flips is too long (D0 / DK0):** 18-22 bars on average, a third to a half of them at the
  30-bar cap. The model's view near 0 carries no edge, so these trades give back what the tail earned.
- So the signal lives in the outer ranks at entry and while the trade is held. The rank, not the sign, says when the
  view is gone.

## Next hypotheses (17l)
1. **Robustness of DK20 on Y365 (17m, to pre-register now):**
   - per seed;
   - a placebo (K's entries thinned at random to DK20's count, the same exit);
   - no5;
   - long / short;
   - the keep band (15 % / 25 %) and the cap (20 / 40 bars).
2. **Confirmation:** DK20 on Y365c (17h's job) and on round 18's arms when they finish, with the same reader. A
   confirmation there makes DK20 the judged taker book.

## Round 17m (pre-registered "Round 17m", `readers/dynamic_robust.py`, `logs_round17/dynamic_robust_y365.txt`): DK20 is robust on Y365
Relative book, taker, per capital (each line / its own mean exposure):

| reading | day [block90] | folds > 0 | max DD | Calmar | condition |
|---|---|---|---|---|---|
| DK20 | +0.163 % [+0.065, +0.276] | 7/7 | 28.9 % | 2.05 | |
| seed 0 / 1 / 2 / 3 | +0.122 / +0.156 / +0.103 / +0.118 % | 7 / 7 / 6 / 6 | 32-37 % | 1.41 / 1.63 / 1.02 / 1.21 | **4 / 4 above 0** |
| placebo (E's entries thinned at random to K's count, same exit; 30 draws) | mean +0.095 %, p95 +0.114 %, max +0.120 % | | | | **DK20 above the max** |
| band 15 % / 25 % | +0.157 / +0.136 % | 7/7, 7/7 | 30 / 33 % | 1.94 / 1.49 | **stable** |
| cap 20 / 40 bars | +0.165 / +0.167 % | 7/7, 7/7 | 31 / 30 % | 1.91 / 2.05 | **stable** |
| long only / short only | +0.190 / +0.079 % | 7/7, 6/7 | 36 / 96 % | 1.92 / 0.30 | (printed) |
| no5 | +0.019 % [-0.112, +0.137] | 3/7 | 113 % | 0.06 | (printed) |

- **DK20 is robust on Y365 by 17m's three conditions.**
  - The four-seed ensemble adds to every single seed (Calmar 2.05 against 1.02-1.63).
  - The exit rule earns part of it by itself: the placebo, random entries from E with the same exit, earns +0.095 %
    a day at taker.
  - K's selection adds the rest (+0.163 % against a placebo max of +0.120 %).
- **What does not change:**
  - **Concentration.** Without each fold's five most-entered coins, DK20 is about 0 (+0.019 %, 3 / 7).
  - TRX is in the five of every fold, with BNB, XMR, INJ, ETH and BTC recurring. These are mostly the low-volatility
    coins of the 23, which the difficulty size (clip(mean s / s, 0.2, 5)) weights up.
  - **The long side carries it.** The short-only book has a 96 % drawdown per capital.
- **Next:**
  - **Confirm DK20 on Y365c and round 18's arms** with `dynamic.py` (17h's and 17g's jobs), next to their
    pre-registered readings.
  - Then the concentration question (to pre-register): is the edge in low-volatility coins? This is read with an
    equal-size book (w = 1) against the difficulty size. If the equal size keeps the edge spread over more coins, the
    size is the cause; if not, the model's skill is in those coins, and Y365w (more coins of each kind) is the test.

## Round 17n (pre-registered "Round 17n", `readers/dynamic_coins.py`, `logs_round17/dynamic_coins_y365.txt`): where DK20's profit sits
| DK20, relative, taker, per capital | day [block90] | folds > 0 | max DD | Calmar |
|---|---|---|---|---|
| difficulty size (17l) | +0.163 % [+0.065, +0.276] | 7/7 | 28.9 % | 2.05 |
| equal size | +0.220 % [+0.066, +0.403] | 6/7 | 59.8 % | 1.34 |
| difficulty size, no5 | +0.019 % [-0.112, +0.137] | 3/7 | 113 % | 0.06 |
| **equal size, no5** | +0.068 % [-0.120, +0.249] | **3/7** | 154 % | 0.16 |

- **The size is not the cause** (the rule): equal size, no5 fails as the difficulty size does.
- **The profit is not in the low-volatility coins either:**
  - Per coin over the seven folds, 15 of 23 coins are net positive at taker (14 / 23 at equal size).
  - The rank correlation of a coin's net with its calmness is +0.05 (+0.15 at equal size).
  - The best coins span the range: XRP (calm rank 9), BNB (5), TRX (3), SOL (14), XLM (10), INJ (20), ICP (16).
  - BTC, the calmest, loses at both sizes.
  - The top five coins carry 73 % (difficulty) / 79 % (equal) of the net.
- **TRX:** it is entered most (1 080 of 6 400 entries) but earns 15 % of the net. It is in every fold's five because
  K fires on it most, not because it carries the book.
- **Reading:** no5 removes the five coins on which K fires most in each fold (about 40 % of the entries), chosen after
  the fact. The edge per coin is noisy: a typical coin is positive in 3-5 of 7 folds. So the book is a portfolio of
  small, noisy edges over about 15 coins, and losing a third of its entries leaves too few to beat the cost.
  - That makes no5 a test of breadth, which 23 coins cannot pass.
  - Y365w (119 coins) is its real test.
- **The difficulty size does its job:** against equal size it halves the drawdown (29 % against 60 %) for a lower
  return, and raises the Calmar from 1.34 to 2.05. It is a risk control, not the source of the edge.

## Round 17p (pre-registered "Round 17p", `dynamic.py` on eight seeds, `logs_round17/dynamic_y365w2.txt`): two models as one
| DK20 rel, per capital | taker: day [block90] | folds | max DD | Calmar | maker Calmar |
|---|---|---|---|---|---|
| Y365 (4 seeds, 17l) | +0.163 % [+0.065, +0.276] | 7/7 | 28.9 % | **2.05** | 3.29 |
| W2 (4 seeds) | +0.099 % [+0.008, +0.203] | 6/7 | 37.8 % | 0.95 | 2.01 |
| Y365 + W2 (8 seeds) | +0.159 % [+0.078, +0.278] | 7/7 | 32.8 % | 1.77 | 2.96 |

- **Fails** (Calmar 1.77, below Y365's 2.05). The weaker model dilutes the stronger one. Its CI's lower bound is a
  little higher (+0.078 against +0.065), as an eight-seed average is smoother, but the drawdown is larger.
- The NaN-safe mean was added to `dynamic.py` for this reading. W2's tables miss some of Y365's rows. The four-seed
  results are unchanged.
- **Reading:** models are worth combining when they are about as good, as seeds of the same model are (17d / 17m).
  W2 differs from Y365 only by the scaling that makes Y365 better, so it adds noise, not a view. A combination should
  use a model with a different view (another horizon, round 18's H10 / H20, or another feature set), and is judged
  the same way.
