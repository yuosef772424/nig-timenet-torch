# C1b / C1c: E5's profit sits in a few coins and a few days, the coins change from fold to fold, and the model's other signals do not pay

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round C1b" (rules) and "Round C1c" (a
description), both written before they ran (owner requests, 2026-12-08).
Status: FINAL.
Failure reading: not applicable (an audit of the adopted book, not a trained arm)

Runs on Y365's four seeds (`modular-rolling-y365-001` and `y365b-001`), on Colab at low priority beside the X1 arm:
- `readers/c1b_concentration.py` → `logs_roundx1/c1b_concentration.txt`; with the information lines, the rerun
  `c1b_concentration2.txt`;
- `readers/c1c_per_coin.py` → `logs_roundx1/c1c_per_coin.txt`.

Day P&L is on ens_books' scale (the day sum of the trades), as in `c1-crowding-001.md`.

## C1b: the pre-registered rules
| rule | measured | verdict |
|---|---|---|
| without the top 5 coins (rerank on the other 18): 90 % CI > 0 and >= 5/7 folds | -0.076 % a day [-0.785, +0.635], 2/7 | **fails** |
| without the best 5 % of days (61 of 1218): mean > 0 with a CI > 0 | -0.986 % [-1.644, -0.312] | **fails** |
| best 10 days < 50 % of the total | 49 % | holds, barely |

**Verdict:** concentration is E5's named risk. Under the rule it is not traded with money before a sizing or
universe rule that holds out of sample is pre-registered.

## C1b: what the data say
- **By coin:**
  - TRX 22.3 %, ICP 16.6 %, XRP 16.5 %, INJ 16.5 % and XLM 12.5 %: the top 5 hold 84 % of the total.
  - 15 of 23 coins are positive. NEAR (-6.8 %), LTC, DOT, ADA, FIL and BTC (-1.8 %) lose.
  - Without the top 5, cut (their trades removed): +0.210 % a day [-0.316, +0.727], 5/7.
- **By day:**
  - all days: +1.324 % [+0.492, +2.171], 50.8 % of days positive;
  - without the worst 5 %: +3.328 %;
  - **without both tails: +1.001 % [+0.461, +1.557].**
  - The best 10 days sum to +790 % of a +1613 % total; the worst 10 to -564 %.
- **Information, added after the pre-registration and counted for nothing:**
  - **5 random coins removed** (rerank, 40 draws): every draw stays positive. The median is +1.138 % a day, and
    the 5 % quantile is +0.431 %.
  - **A coin's profit does not persist.** The rank correlation of a coin's fold P&L with its earlier folds is
    +0.01, -0.16, -0.19, +0.38, -0.12 and +0.00 for folds 1-6.
    - The coins profitable before earn +823 % over folds 1-6, the others +627 %. There are more of the first
      (12-16 against 7-11 a fold), so the per-coin edge is about equal.

## C1c: every signal traded, per coin (a description)
The four seeds' decision probabilities are averaged, and every row is traded with a 5-bar hold. The capital P&L is
the summed net / 5, one unit per coin over the seven test windows.

| way, move | trades | long | hit | gross / trade | maker cap. P&L (23 units) | taker | coins > 0 maker / taker |
|---|---|---|---|---|---|---|---|
| argmax, rel | 153 000 | 57 % | 48.6 % | +0.019 % | -636 % | -4308 % | 13 / 0 |
| argmax, abs | 153 000 | 57 % | 49.1 % | +0.101 % | +1871 % | -1801 % | 18 / 4 |
| sign, rel | 167 279 | 56 % | 48.8 % | +0.021 % | -638 % | -4653 % | 12 / 0 |
| sign, abs | 167 279 | 56 % | 49.1 % | +0.094 % | +1811 % | -2204 % | 17 / 5 |

- **Flat is rare:** 3-5 % of rows in folds 0-4, and 17 % / 24 % in folds 5 / 6.
- **The long lean is strong on the large coins:** TRX 89 %, BTC 88 %, BNB 76 %, XMR 73 % and ETH 69 %.
- **rel, the best and worst coins:**
  - best: INJ +0.119 % a trade, XRP +0.114 %, ICP +0.094 %;
  - worst: LTC -0.133 %, XMR -0.107 %.
  - At taker, no coin is positive.

## Where it is right and where it fails
- **E5 earns in the extremes only.** Its top / bottom pick earns +0.19 % gross a trade (17d). Every signal
  together earns +0.02 % on the relative move, below any cost.
  - This is the "body ranks backwards, tails earn" reading of round 17 again, now coin by coin.
- **The abs lines look better only by the long lean in a rising market.** BTC's +0.12 % a trade at 88 % long is
  about its own 20 h drift over 2023-2026. On the relative move the same signals lose.
- **Which coins carry E5 changes from fold to fold** and cannot be told in advance: no causal coin choice helps.
  Any 5 random coins can go, so it is the coins that move most in a period that carry it, not a fixed set.

## Bias and limits
- **The decision head leans long because it was trained on the absolute 5-bar move** (payoff `relative: false`),
  so it learned the market's rise as well as the coins' differences.
- **The top-5 removal picks its coins with hindsight.** That is why the random draw is printed beside it.
- **Dropping the best 5 % of days is harsh on any right-skewed book.** The two-tailed trim, which keeps the CI
  above 0, is the fairer view of the body.
- C1c's CIs are over rows, not blocks, so they are too narrow. They are printed for orientation only.

## Next hypotheses
1. **The relative decision arm** (payoff `relative: true`): the head learns what the book trades, the coins'
   differences, not the market's rise. A one-change arm, judged against its own seed set.
2. **Concentration needs breadth, not a coin choice:** more coins of similar liquidity, sized by risk (round 20's
   wide universe added no edge at stride 8; at stride 1 it is untested). A cap on any coin's share of the risk
   is a sizing rule to pre-register.
3. **Paper trading, if done before the above, is E5 only:** the extremes, maker, all coins. Never every signal.
