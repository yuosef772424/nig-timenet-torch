# PICK: the risk filter with a 3 ATR target raises the replay from 16 to 23 % a year and halves the fall; choosing filters honestly gives about 20 %, and the gain over the plain book is not shown

Pre-registration: `docs/audit/2026-12-24-pick/PREREGISTERED.md`; all rows in `reading.txt` beside it. MASTER's recorded trades, 2022-07 .. 2026-06, 198 books, marked every day, after 0.16 % a trade and funding.
Exploratory: these years have been read many times.

Status: FINAL. Rule 1 (WALK): NOT SHOWN. PICK runs on paper from 2026-12-25.

Failure reading: not applicable (filters and exits on recorded trades of one model; no model was trained or judged).

| four years | net, % a day | a year, % of capital | Sharpe | largest fall % | worst day % | mean gross |
|---|---|---|---|---|---|---|
| plain | +0.044 [0.009, 0.078] | 16.0 | 1.15 | 13.2 | -3.9 | 0.86 |
| SHORTS filter | +0.054 [0.020, 0.086] | 19.6 | 1.50 | 9.1 | -3.1 | 0.86 |
| **PICK: SHORTS and 3 ATR** | +0.063 [0.033, 0.091] | 23.0 | 1.88 | 7.5 | -3.5 | 0.86 |
| PICK x 1.5 | +0.095 | 34.5 | 1.88 | 11.1 | -5.2 | 1.29 |
| PICK x 2 | +0.126 | 46.0 | 1.88 | 14.6 | -6.9 | 1.73 |

| chosen on past days only, 2023Q3 .. 2026Q2 | net, % a day | a year | Sharpe | largest fall % |
|---|---|---|---|---|
| plain | +0.046 | 16.8 | 1.18 | 13.2 |
| WALK, the best book of the past | +0.054 | 19.8 | 1.48 | 8.1 |
| the ten best of the past | +0.051 | 18.7 | 1.59 | 6.8 |
| best in hindsight | +0.071 | 26.1 | 1.90 | 8.4 |

## Reading
- **WALK less plain is +0.008 [-0.019, 0.037]: NOT SHOWN.** About a third of the gain that hindsight shows (+0.026) is left when the choice sees only the past.
- **The risk is what the filter improves.** The choice took the SHORTS filter in all 12 quarters and the 3 ATR target in 9, so the parts of PICK are what the past itself points to.
- **PICK less plain: +0.019 [0.001, 0.037]**, chosen after it was seen. Five RANDOM books gain +0.014 [0.001, 0.027] from the same two steps: most of it is a better way to trade these coins and not skill of MASTER.
- **SIZE:** scaled to the plain book's volatility day by day, PICK gives +0.069, and its worst day is -6.4 %: the scaling adds little and makes single days worse. The expected gain at equal risk (30 to 50 %) was
  wrong; it is 9 %.
- **More capital at work multiplies the profit and the loss alike.** The sealed coins gave the plain book +0.010 a day and not +0.053, so a size chosen from this table would be too large if that is the truth.

## What was not verified
Real fills, slippage on the target and in jumps, margin and liquidation with more than 1 x, and the sealed coins (not opened).

## A small capital with leverage (information, for the phone desk `apps/xs-trader`; owner 2026-12-24)
PICK's trades with equal amounts, only the strongest `k` a side each day; rows in `docs/audit/2026-12-24-pick/small.txt`. Largest fall by the size of the whole book in multiples of the capital:

| trades a day | x1 | x3 | x5 | x10 |
|---|---|---|---|---|
| 6 | 31 % | 74 % | 93 % | liquidated |
| 10 | 19 % | 49 % | 72 % | liquidated |
| 20 | 11 % | 30 % | 47 % | 77 % |

The size of the whole book decides the risk, not the leverage number of a trade: with cross margin a high leverage only holds back less margin. So the desk takes the highest leverage and the smallest order, always with
cross margin, and caps the whole book at 3 times the capital (1 to 5 by the owner).

## Do the buys lose by nature? (information; owner 2026-12-24)
No: they follow the market. `docs/audit/2026-12-24-pick/sides.txt`, % of capital after cost, years from July; the basket is all judged coins, without cost.

| year | buys | sells | buys less basket | sells less basket |
|---|---|---|---|---|
| 2022 | +24.2 | -6.4 | +16.3 | +6.2 |
| 2023 | +20.1 | -3.7 | -5.0 | +24.6 |
| 2024 | +6.1 | +29.0 | +7.0 | +30.6 |
| 2025 | -12.6 | +35.7 | +7.9 | +18.3 |

The buys gained in 9 of 9 quarters with a rising basket and in 1 of 7 with a falling one. Against the basket the sells are the stronger side; the buys mainly pay for the hedge.

## The best model for buys alone (information; owner 2026-12-24, who asked for the top 5 %)
`docs/audit/2026-12-24-pick/buys.txt`: MASTER's highest-ranked coins, equal amounts, target 3 ATR, five days; % a trade after cost and funding, years from July.

| bought | net a trade | by year | less the basket, 90 % interval | largest fall at 1 x |
|---|---|---|---|---|
| all coins | -0.03 | +0.23 +0.41 -0.23 -0.56 | -0.16 | 64 % |
| top 10 % | +0.45 | +0.91 +0.73 +0.21 -0.07 | +0.32 [+0.05, +0.52] | 34 % |
| **top 5 %** | **+0.62** | +1.25 +0.94 +0.24 +0.03 | +0.49 [+0.13, +0.77] | 31 % |

Against it: arm IR (`ir-001.md`) loses 0.07 / 0.00 % a trade and 0.17 % against the market; the panel arms (`panel-001.md`) show +0.40 .. +0.63 % on their best cell of a grid on one split, with 13 to 16 winning weeks of 32 to 40, and their
whole book loses. So the phone desk offers MASTER's top 5 % (`strategy: buy5`: the stronger half of the day's buys) and not IR. It is not hedged: the size is capped at 1 x. MASTER was chosen on these years, so the number is optimistic.

## PANEL and IR as nominators beside MASTER (information; owner 2026-12-24: no model is relied on, each only proposes trades)
`docs/audit/2026-12-24-pick/nominate.txt`: what each model proposes to buy at 00:00 UTC, 2023-01-08 .. 2026-06-08, every day judged by a fold that had not seen it; entry 04:00, five days or 3 ATR, % a trade after cost and funding. PANEL
= `panel-rolling-001` (relative_rank_loss), IR = `rolling-ind-001` arm IR, two seeds each.

| nominated | a day | net a trade | by year 2023 .. 2026 | less all judged coins, 90 % interval | largest fall at 1 x |
|---|---|---|---|---|---|
| any of the three, top 5 % | 15.4 | +0.30 | +1.08 +0.77 -0.51 -0.69 | +0.33 [+0.13, +0.56] | 38 % |
| MASTER top 5 % | 8.7 | +0.56 | +1.40 +1.07 -0.35 -0.44 | +0.59 [+0.29, +0.90] | 35 % |
| PANEL top 5 % | 4.4 | +0.10 | +0.84 +0.77 -0.83 -0.91 | +0.17 [-0.01, +0.38] | 47 % |
| IR top 5 % | 4.4 | -0.09 | +1.09 +0.09 -0.80 -1.52 | -0.02 [-0.32, +0.25] | 65 % |
| PANEL top 5 % and MASTER top fifth | 1.3 | +0.34 | +0.86 +0.68 -0.04 -1.07 | +0.44 [+0.01, +0.95] | 28 % |

At their own 8-hour horizon both lose after cost (-0.14 and -0.17 %, the same as all coins). Agreement with MASTER does not beat MASTER's own top 5 %. The phone desk offers each list alone and the union (`nominees`), shows
every model's standing for a coin, and in a past test the result by nominator. MASTER stays the strongest nominator; IR has no evidence for it. The desk runs the last fold's weights, trained on candles up to about December 2025; its port
gives the recorded forecasts (12 comparisons, order 1.0000, largest gap 9.2e-05; IR's seed 1 had no separate table to compare with).

### PANEL's own rule in the desk (owner 2026-12-24, who asked whether the desk gives the tested result)
The daily top 5 % above is not the rule that earned in PANEL's walk-forward. That rule buys every coin whose forecast reaches the 90th percentile of the fold's validation forecasts, every 4 hours, for 8 hours, no target; the audit of it
(`docs/audit/2026-12-24-xs-battery` on the branch `claude/intelligent-cerf-xafuox`) gives +0.15 % a trade after cost and, as an account, about +17 % a year with a fall of 15 %, by year (seed 0 / 1) 2023 +14 / +18, 2024 +39 / +44, 2025 +8 / +4,
2026 to June -3 / -4. It earns by when it buys: random coins at its hours keep +0.040 of its +0.047 a day. Entering one hour late takes about two fifths of the profit. Signals of more than 30 coins made +0.31 / +0.34 % a trade, all others -0.10 %.

The desk has it as `panel8`: each seed buys above its own line, half the amount each. The lines (first 0.001625 and 0.000956, since 2026-12-25 the exact ones, see below) were rebuilt by `readers/panel_line.py` because the recorded validation table is over the connector's size limit; with them fold 6 gives
-2.84 / -4.06 % as an account where the record has -2.79 / -3.93 %. The desk's past test on 2026-02-01 .. 02-12 enters 1694 of the 1702 recorded trades and 11 others at the edge of the line; the middle gap in the net is 0.017 % (next open against last close).

### PANEL's rule without ever closing a loser (owner 2026-12-25)
The owner's idea: a losing trade is not closed but forgotten; when its coin is picked again, the position grows by its own loss (down 50 %: half is added). `readers/hold_losers.py`, output `hold_losers.txt`, rules and expectation written before the
first run; the CASH / SLOT readings were added after ASKED used up the account. The lines of all folds (`panel_lines.json`) are solved from the recorded fold results: the seven folds of both seeds agree to 1e-12 and the number of trades is the recorded
one (68121 / 65955), so the desk now has the exact lines (0.00163205, 0.00096149) in place of the rebuilt ones. Open losers count at the price of the moment. 2023-01-07 .. 2026-06-15, seed 0 / 1:

| | a year | largest fall | closed trades won | held, mean |
|---|---|---|---|---|
| RULE, closed after 8 h | +16.6 / +17.0 % | 20 / 18 % (at 4 h closes) | 52 / 53 % | 9 % of the capital |
| ASKED, money borrowed when needed | account gone 2024-07 / 2023-06 | 100 % | 99.9 / 100 % | up to 59 / 15 times |
| CASH, the same without borrowing | -12.3 / -13.3 % | 82 / 80 % | 99.7 % | 97 % |
| NOADD, losers kept, nothing added | +1.7 / +0.1 % | 50 / 50 % | 99.6 % | 56 % |
| ANYTIME, closed as soon as it has gained | -14.5 / -13.1 % | 79 / 77 % | 99.9 % | 90 % |
| BASKET, all coins at CASH's size, no model | -11.0 / -10.9 % | 79 / 79 % | | 102 % |

Read: the share of winners goes to 99.7 % because the losers are never counted, and the money ends in them: about 185 of the 202 slots are open at the end, 68 % down on average, the oldest for 2.3 years. The account becomes a basket of all coins and
follows it (+84 / +61 % in 2023, about -65 % in 2025). PANEL's profit is in when it is out of the market; a rule that stays in gives that up. The addition makes it worse than keeping the losers alone. Not taken into the desk.

### PANEL's rule with trades kept in an uptrend (owner 2026-12-25)
`readers/hold_trend.py`, output `hold_trend.txt`, arms and the bar for "better" written before the run. After its 8 h, and every 8 h from then on, a trade is not closed while its coin is in an uptrend on the 4 h candles: close above its mean of 200, or
Supertrend 10 / 3 up, or either. Seed 0 / 1:

| | a year | largest fall | Sharpe | 2025 | 2026 |
|---|---|---|---|---|---|
| RULE, closed after 8 h | +16.6 / +17.0 % | 20 / 18 % | 0.98 / 1.03 | +8.4 / +3.9 % | -2.4 / -3.7 % |
| losers kept, mean of 200 | +16.7 / +16.3 % | 21 / 19 % | 0.90 / 0.91 | +5.0 / +1.2 % | -3.9 / -4.2 % |
| losers kept, Supertrend | +16.5 / +15.7 % | 21 / 19 % | 0.92 / 0.92 | +3.2 / -1.6 % | -4.4 / -5.4 % |
| losers kept and added to, mean of 200 | +17.0 / +16.9 % | 21 / 19 % | 0.89 / 0.93 | +5.1 / +1.4 % | -3.9 / -4.3 % |
| every trade kept, mean of 200 | +20.8 / +20.1 % | 39 / 36 % | 0.70 / 0.69 | -3.2 / -6.0 % | -7.4 / -10.0 % |
| every trade kept, Supertrend | +16.1 / +16.9 % | 37 / 38 % | 0.65 / 0.69 | -18.0 / -19.4 % | -9.4 / -12.3 % |

Read: no arm beats the rule in both seeds and in the fall as well. The filter removes the disaster of never closing (above), because a loser is cut when its trend breaks, but what is left is the rule itself: PANEL buys after falls, so few losers are in an
uptrend and the mean life of a trade goes from 8 to 12 hours. Keeping every trade earns 3 to 4 points more a year for twice the fall, all of it from 2023; 2025 and 2026 are worse in every arm. Not taken into the desk.

## Any model, buys or sells alone, any share of the coins (information; owner 2026-12-25)
The phone desk takes its models from a register (`apps/xs-trader/app/models.py`): each daily model gives a score a coin, and the owner chooses the model, the side (both, buys, sells) and the share of the coins (the best one, 5, 10, 20, 100 % or
any number). `both` is MASTER's book (beta-neutral, 1 / volatility); one side alone has equal amounts and at most 1 x. Of the sells the riskiest fifth is dropped (SHORTRISK). On paper every model and side has its own book.

MANY is new there: the arm `many` of round ARCH (`arch-001` to `arch3-001` on the branch `claude/zealous-hamilton-c9i3m3`), not `many_vol`: that one was better on the days read and worse on 2026-07 .. 11 (-0.054 against +0.028 % a day; MASTER
+0.070). Over four years `many` is level with MASTER (+0.058 against +0.053 % a day). Its weights had not been kept, so seeds 20 to 23 were trained again on fold 2026Q2 (`readers/many_train.py`); the port gives PyTorch's order on three days exactly.

`readers/records.py`, output `records.txt`: 70 choices, chosen by the app's own code, 2023-01-08 .. 2026-06-08, a fifth of the capital a day at fixed size, target 3 ATR, five days, after cost and funding. MANY: two seeds to 2023Q4, one to 2026Q1, four in
2026Q2. The share of 10 %:

| | net a trade | a year | by year 2023 .. 2026 | largest fall |
|---|---|---|---|---|
| MASTER both | +0.47 | +22 % | +8 +32 +24 +13 | 7 % |
| MASTER buys | +0.26 | +30 % | +89 +63 -42 -6 | 37 % |
| MASTER sells | +0.74 | +38 % | -60 +26 +111 +53 | 95 % |
| MANY both | +0.44 | +22 % | +18 +35 +21 +3 | 8 % |
| MANY buys | +0.21 | +25 % | +89 +59 -38 -25 | 38 % |
| MANY sells | +0.75 | +40 % | -45 +36 +111 +36 | 85 % |

Read: sells alone have the highest net a trade and the deepest fall; they lose about half the capital or more in the rising 2023 and earn most in the falling 2025 and 2026, as buys alone do the other way round. Only both sides together, of MASTER or
MANY, earn with a fall of 10 % or less (shares of 5 to 20 %). The best coin alone is noise (one trade a day). PANEL and IR have no sells: every share of PANEL's loses, and the capital is gone on the way in all of them. The net here is the mean over trades; the
table of nominators above has the mean over days. 70 choices were looked at on days MASTER was chosen on: the best cell is optimistic, and none of this is a rule.

### Buys only above the 4 h mean of 200, sells only below it (owner 2026-12-25)
`readers/side_of_mean.py`, output `side_of_mean.txt`; arms and the bar for "better" written before the run, the sells before any result was read. FILTER ignores a trade on the wrong side of the mean and leaves its money idle; AMONG picks the
share only among coins on the right side. The share of 10 %, net a trade / profit a year / largest fall:

| | PLAIN | FILTER | AMONG | the trades FILTER ignores |
|---|---|---|---|---|
| MASTER buys | +0.26 / +30 % / 37 % | +0.32 / +18 % / 27 % | +0.44 / +36 % / 33 % | +0.20 |
| MANY buys | +0.21 / +25 % / 38 % | +0.19 / +14 % / 31 % | +0.47 / +37 % / 43 % | +0.23 |
| MASTER sells | +0.74 / +38 % / 95 % | +0.74 / +27 % / 49 % | +0.71 / +66 % / 66 % | +0.74 |
| MANY sells | +0.75 / +40 % / 85 % | +0.71 / +27 % / 42 % | +0.64 / +75 % / 47 % | +0.82 |
| MASTER both | +0.47 / +22 % / 7 % | +0.53 / +16 % / 20 % | | +0.39 |
| MANY both | +0.44 / +22 % / 8 % | +0.43 / +14 % / 17 % | | +0.47 |

Verdict by the bar: NOT better, for buys and for sells. No 90 % interval of the gain a trade is above zero for MASTER or MANY, and at 5 % the filter lowers MASTER's buys (+0.41 to +0.27). The ignored trades earn as much as the kept ones: the
models also earn against the trend. FILTER's smaller fall is mostly the money left idle. With both sides it takes the hedge away and the fall goes from 7 to 20 %. AMONG for sells has a much better year and fall (MANY 5 %: +100 % a year, fall 41 %) with
the same net a trade: it holds fewer coins, and more on days when few are below the mean. That is a lead seen after the fact, not a result.

PANEL's own rule (8 h) gains: a trade +0.14 / +0.15 to +0.31 / +0.38 %, fall 20 / 18 to 5.6 / 4.7 %, for a profit of +10.2 / +11.0 % in place of +16.6 / +17.0 % a year. `readers/panel_above_mean.py` (written after that was seen,
`panel_above_mean.txt`): drawing as many coins at random from each signal's picks gives nearly the same (+9.6 / +10.2 % a year, fall 5.5 / 4.6 %, Sharpe 1.28 / 1.47 against 1.34 / 1.55). So the gain is in WHEN it buys (signals at which many of the picked
coins are above their mean), not in which coin. The Sharpe's gain has an interval that includes zero in both seeds, most of the profit is in ten days as before, and 2026 loses with and without the filter. Not taken into the desk (owner).
