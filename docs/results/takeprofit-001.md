# TAKEPROFIT: no profit target from 0.5 to 3 ATR is shown to help MASTER; a near one raises the hit rate to 73 % and lowers the profit of the book; a stop at 0.5 ATR hurts

Pre-registration: `docs/audit/2026-12-24-take-profit/PREREGISTERED.md`; all rows in `reading.txt` beside it. MASTER's recorded trades on 1,456 days of 2022-07 .. 2026-06, exits read on four-hour candles, after 0.16 % and
funding, the market left in. Exploratory: these years have been read many times.

Status: FINAL. Five targets: NO DIFFERENCE SHOWN. Stops: 0.5 ATR HURTS, the other four NO DIFFERENCE SHOWN.

Failure reading: not applicable (exit rules on recorded trades of one model; no model was trained or judged).

| the traded tenth a side | hit % | target reached % | mean win / loss % | net a trade % | book, % of capital a day | less no target [CI99] | halves |
|---|---|---|---|---|---|---|---|
| no target | 51.4 | | +9.67 / -9.59 | +0.313 | +0.044 | | |
| 0.5 ATR | 72.6 | 69.6 | +4.40 / -10.76 | +0.248 | +0.028 | -0.016 [-0.060, 0.027] | +0.010, -0.042 |
| 1 ATR | 58.9 | 44.1 | +7.44 / -9.85 | +0.344 | +0.042 | -0.002 [-0.044, 0.040] | +0.019, -0.022 |
| 1.5 ATR | 54.2 | 27.2 | +8.84 / -9.63 | +0.374 | +0.048 | +0.004 [-0.033, 0.039] | +0.017, -0.009 |
| 2 ATR | 52.5 | 16.9 | +9.37 / -9.55 | +0.380 | +0.050 | +0.006 [-0.024, 0.034] | +0.011, +0.000 |
| 3 ATR | 51.7 | 7.2 | +9.68 / -9.54 | +0.391 | +0.053 | +0.009 [-0.009, 0.025] | +0.009, +0.010 |

## Reading
- **The hit rate is not evidence.** The RANDOM signal reaches 71.5 % with a target of 0.5 ATR and still loses.
- **The small gain of 3 ATR is not MASTER's.** The same target gives the RANDOM book +0.009 as well. It comes from the shorts: a target sells into a fall before it bounces. On the longs a near target costs: +0.264
  becomes -0.016 at 0.5 ATR, because it cuts the few large winners that pay for the leg.
- **Stops cut the shocks and cost more than they save.** At 0.5 ATR the worst 1 % of trades falls from -72 to -18 %, and the book from +0.044 to -0.006 a day. Every stop has a lower net than none on both halves, and real stops
  slip in a jump, which is not counted here. So a wider or tighter stop is not the answer to the shocks; choosing the shorts (SHORTRISK) stays the better idea.
- The base is +0.313 here and +0.332 in `whenfails-001.md`, because this reading keeps about a hundred trades of coins that stopped trading during the hold.

## What was not verified
Targets with a maker order (cheaper), a freed place filled at once by a new trade (at 0.5 ATR a trade lasts 2.5 days and not 5), a trailing stop, and a target and a stop together.

# Part 2: the same exits with the dangerous trades left out
Registered as part 2 of the same file before its numbers; rows in `reading2.txt`. SHORTS drops the riskiest fifth of the shorts each day by the walk-forward risk, BOTH the riskiest fifth of each leg.

**With the filter on, no target is shown to help** (rule: SHORTS with a target less SHORTS without). Stops at 0.5, 1 and 3 ATR HURT.

| MASTER, SHORTS filter | trades | hit % | net a trade % | book, % a day | largest fall % | less no target [CI99] |
|---|---|---|---|---|---|---|
| no filter, no target | 48,056 | 51.4 | +0.313 | +0.0439 | 12.5 | |
| filter, no target | 42,619 | 50.7 | +0.418 | +0.0539 | 7.1 | |
| 0.5 ATR | 42,619 | 72.0 | +0.247 | +0.0311 | 11.4 | -0.0228 [-0.0670, 0.0189] |
| 1 ATR | 42,619 | 58.2 | +0.342 | +0.0434 | 9.4 | -0.0105 [-0.0534, 0.0320] |
| 1.5 ATR | 42,619 | 53.5 | +0.434 | +0.0558 | 8.0 | +0.0019 [-0.0354, 0.0391] |
| 2 ATR | 42,619 | 51.8 | +0.444 | +0.0574 | 6.4 | +0.0036 [-0.0265, 0.0326] |
| 3 ATR | 42,619 | 51.0 | +0.478 | +0.0631 | 6.5 | +0.0093 [-0.0091, 0.0258] |

- **The filter:** +0.0100 a day [-0.0017, 0.0226] for MASTER and +0.0060 [0.0003, 0.0120] for the mean of ten RANDOM books. The net of a short goes from +0.361 to +0.616 %, its worst trades from -72 to -54 %
  (all trades, worst 1 %). These are the days on which the filter was first read, so this repeats a known result and adds no evidence.
- **On the longs it does not help:** BOTH gives -0.0026 [-0.0179, 0.0131]. The dangerous longs are also the ones that rise most.
- **Filter and 3 ATR together:** +0.0193 [0.0032, 0.0358] over the plain book. This is the best of many rows, picked after the reading, and the RANDOM books gain +0.0142 [0.0029, 0.0254] from the same two
  steps. So most of it is a property of the coins (jumps up that hurt shorts, falls that bounce) and not of MASTER. It is a real candidate for how to trade, and only new days can judge it.
- With the target the RANDOM books still lose (-0.0132): the exits and the filter do not make a book by themselves.
