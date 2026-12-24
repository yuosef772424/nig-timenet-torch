# WHENFAILS: the models know something, one shock hides it, and half of the shock losses sit in shorts whose danger was visible

Pre-registration and amendment 1: `docs/audit/2026-12-24-when-fails/PREREGISTERED.md`. Full tables beside it: `reading.txt`, `reading2.txt`, `samples.txt`. Saved scores only, open coins,
2022-07 .. 2026-06, CPU. The recorded nets came back exactly (+0.053, +0.031, +0.020). These years have been read many times: **nothing here shows that a model earns.**

Status: FINAL. Rule SQUEEZE on both legs FAILS. The yardstick EXPECTED is NOT VALID and judges nothing. One REAL condition out of 25.

## The owner's question: is one number fair?
Partly right, and the obvious repair is wrong.
- **Right:** a trade of the worst 1 % loses 65 to 75 %, as much as 15 to 17 median wins. RANDOM books show the same (14.6), so this is the market and not the model. The money number of one
  half (0.02, 0.06) is within what a few such coins move.
- **Also true:** the best 1 % of trades bring 11 to 12 % of all gains. Shocks pay as well as cost.
- **Do not forgive losses only.** With only the losses clipped at 20 % a day, RANDOM books go from -0.029 to +0.014 on 2024-26 and MOM30 from 0.070 to 0.195. (On 2022-24 RANDOM stays below 0,
  so the prediction held on one half only.)
- **Clipping both sides is not fair either:** it lifts LOWVOL from -0.094 to +0.012, because it forgives whoever shorts dangerous coins. The better yardstick, which charges the average
  shock of the coin's risk class, missed its validity bar by a hair (LOWVOL 0.0112, bar 0.010), so no model is read with it.
- **What can be used today:** money less the same book on RANDOM signals, which meet the same market and pay the same cost (added after the readings, no rule):

| % a day [CI95] | 2022-24 | 2024-26 | four years |
|---|---|---|---|
| MASTER | +0.075 [0.028, 0.117] | +0.092 [0.042, 0.140] | +0.083 [0.049, 0.117] |
| OWNMSE | +0.074 [0.032, 0.115] | +0.052 [0.001, 0.104] | +0.063 [0.029, 0.097] |
| DIRECT158 | +0.070 [0.026, 0.112] | +0.030 [-0.024, 0.084] | +0.050 [0.015, 0.084] |

This measures knowledge, not profit: about 0.030 of it only pays the costs.

## The profit of one trade (owner's question, `per_trade.txt`)
Mean of a five-day trade over the basket after 0.16 % cost and funding, % of the trade [CI95], every trade with the same weight. ALL: every coin on every day, long above the middle of the
day's score and short below it.

| | trades | traded: 10 % a side | ALL coins (240,000 trades) |
|---|---|---|---|
| MASTER | 48,134 | **+0.323** [0.108, 0.548] | +0.054 [-0.029, 0.143] |
| OWNMSE | 48,128 | +0.132 [-0.107, 0.374] | -0.054 [-0.163, 0.058] |
| DIRECT158 | 48,138 | +0.010 [-0.245, 0.262] | -0.121 [-0.227, -0.009] |
| one RANDOM signal | 48,121 | -0.034 [-0.121, 0.052] | -0.127 [-0.173, -0.080] |

Before cost ALL earns +0.240, +0.143, +0.081 and +0.031: the score carries information over the whole list and the most for its ends, but only MASTER's ends clearly pay the cost.

With the market left in, so that a coin that rises 3 % counts 3 % (`per_trade_raw.txt`; entry price to the price five days later): MASTER traded +0.332 [0.115, 0.566], ALL +0.098 [0.002, 0.201]; OWNMSE
+0.174 and -0.054; DIRECT158 +0.069 and -0.116; one RANDOM signal -0.043 and -0.111; buying every coin -0.168 [-1.099, 0.721]. Longs and shorts are equal in number, so the market cancels; it shows in the
sides: MASTER's traded longs earned +0.717 on 2022-24 and -0.046 on 2024-26, its shorts -0.149 and +0.774.

## What the model learned
To choose better than chance, all three over four years. On trades without a shock the short leg earns +0.133 to +0.154 % a day before cost, the long leg +0.031 to +0.044.

## Where it is right and where it fails
- **It fails in the shorts.** 4 to 6 % of the shorts meet a shock (longs: 0.5 to 0.9 %). They cost -0.078 (MASTER), -0.102 (OWNMSE), -0.117 (DIRECT158) a day: **59 to 76 % of what all other shorts earn.**
- **It is right in the longs of coins that already moved.** Longs whose largest daily move of the last 30 days is high beat calm longs by 118 bp a trade (z 4.2; OWNMSE 89, z 3.6): REAL by the
  rule. The check cuts it down: RANDOM longs show 30 (highest of 20: 55), and on 2024-26 they show 62 against 78 for MASTER and 36 for OWNMSE. There it is the market and not a skill.
- HINT: longs with high funding do worse (-68 bp), shorts of the most volatile coins do worse (-77 bp).
- **No state of the market known beforehand tells when the book will fail:** trend, volatility, dispersion, recent shocks, funding, disagreement of the seeds and the book's own last 20 days all
  have |z| at or below 1.7 for MASTER. Switching the model off after losses has no support here. A small effect would not be seen.

## The samples it failed on
70 of MASTER's 100 worst events are shorts, 81 of OWNMSE's, 84 of DIRECT158's. Two kinds (risk = rank of the predicted shock risk that day, 1 is the most dangerous):

| | example | cost, % of capital | risk before |
|---|---|---|---|
| visible danger | short HIPPO 2025-10 | -2.9 / -2.1 / -4.1 | 0.92 to 0.96 |
| visible danger | short ALPACA 2025-04 | -1.6 / -2.2 / -3.7 | 0.98 to 1.00 |
| visible danger | short HIFI 2025-09 | -2.2 / -1.9 / -2.1 | 0.96 to 1.00 |
| not visible | long FTT 2022-11 (the fall of FTX) | -3.2 / -1.7 / not in the list | 0.22 to 0.29 |

Visible means that the coin was known to be dangerous, not that the day was known.

## Bias
The models put their shorts on dangerous coins. An up shock comes on 2.5 % of all coin-days and on 4.1 to 5.7 % of the shorts.

## Selective use
- Shocks can be ranked beforehand: AUC between the coins of a day 0.75 up and 0.87 down. Volatility alone gives 0.71 and 0.81, so most of it is volatility.
- **Registered rule, the riskiest fifth of both legs dropped: FAILS.** Against random drops MASTER -0.004 [-0.021, 0.012], OWNMSE +0.011 [-0.006, 0.027]. It throws away the longs that pay: the riskiest
  fifth of MASTER's longs earns half of that leg.
- **Shorts only, chosen after seeing that, so a hypothesis:** the riskiest fifth of the shorts holds 45 to 51 % of the shock losses and between -11 and +8 % of the leg's profit. Without it:

| net, % a day | before | after | less random drops [CI95] |
|---|---|---|---|
| MASTER | +0.053 | +0.063 | +0.011 [-0.000, 0.024] |
| OWNMSE | +0.031 | +0.048 | +0.017 [0.004, 0.030] |
| DIRECT158 | +0.020 | +0.033 | +0.013 [-0.001, 0.028] |

All three are better on both halves. The other two share about 39 % of their trades with MASTER, so this is not three proofs.

## Why it failed
**One named cause: the score says "this coin will fall" and says nothing about how dangerous it is to be wrong, and the book gives it the same place either way.** About half of the shock losses sit in
one fifth of the shorts that earns next to nothing. The other half is spread over the rest and is the price of being short.

## Next hypotheses
1. **SHORTRISK:** the shorts-only filter, frozen, as one more paper book beside MASTERPAPER (registered: `docs/audit/2026-12-24-shortrisk-paper/PREREGISTERED.md`, first day 2026-12-25). Refuted if it does not beat the unfiltered book there. No training.
2. **RISKHEAD:** a second output of our model for the chance of an up shock, used only on the short leg. Refuted if its AUC inside the day is not above the 0.75 of the small LightGBM; that is known before any P&L.
3. Every results note reports money, money less RANDOM, and the shock part of the short leg, in the place of one number.

## What was not verified
A stop-loss (daily prices do not show the path inside a day), other sizes than one fifth, and other definitions of a shock than 20 %. NOCOINS was running and was not read.
