# Round BAND: fading the predicted 4 h high / low loses 0.18 % a trade. A touch of the predicted extreme reverts to the entry price only 43 % of the time, and a breakout costs twice what a reversion earns. The trailing-range bands lose a little more

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round BAND", written 12:24 UTC on
2026-12-12. It is the lead's idea, approved by the owner.

Status: FINAL.

Reader: `readers/band.py`, written and run by a Sonnet agent and reviewed by the lead (fill, skip, take-profit and
time-exit logic read line by line). Candles: the Drive feature store's raw 1 h futures candles. Output on Drive at
`logs_live/band.txt`.

Checks:
- The close at t and at t + 4 h reproduce y_ret on 100 % of rows.
- **H = 1 bar (4 h):** fut_high / fut_low match the next 4 candles' extremes on 100 % of rows, and the next 20 on only
  31 %. So the high / low heads predict the next 4 h bar, not the 20 h hold.

## Pre-registered rules
Folds 0-6, maker entry and take-profit, taker time exit:

| draw | line | fill rate | take-profit share | net / trade | hit | win / loss | day mean | SR / day |
|---|---|---|---|---|---|---|---|---|
| WD | BAND (judged) | 78.9 % | 43.4 % | **-0.180 %** | 0.565 | 0.49 | -0.175 % | -0.450 |
| e8 | BAND (judged) | 78.8 % | 43.1 % | **-0.180 %** | 0.563 | 0.49 | -0.174 % | -0.450 |
| both | BANDB (trailing range) | 82.9 % | 51.5 % | -0.204 % | 0.565 | 0.42 | -0.197 % | -0.555 |
| WD | BAND k = 0.5 (printed) | 90.3 % | 59.1 % | -0.250 % | 0.616 | 0.29 | -0.250 % | -0.684 |

**Verdict: FAIL** (the net mean per trade <= 0 on both draws).
- Every year was negative: 2023 -0.16 %, 2024 -0.17 %, 2025 -0.19 %, 2026 -0.18 % a day.
- Both sides lost: long -0.16 %, short -0.20 % a trade.
- Fold 7 (printed): -0.139 % a trade.

## What the model learned
The range head is a good forecast of HOW FAR the next bar will travel (`hlb-001.md`), and its bands beat the
trailing-range bands here too (SR -0.45 against -0.55). But how far the price travels says nothing about whether a
touch of that distance comes back.

## Where it is right and where it fails
- **The hit rate is above half** (0.56). A touch often does come back.
- **But the losers are about twice the winners** (win / loss 0.49). When the predicted extreme breaks, the price keeps
  going: the realised range is 1.14 times the predicted one on average (`hlb-001.md`), so a break runs on.
- **Closer bands (k = 0.5) make it worse:** more fills and more take-profits (59 %), but the edge to the entry price
  is halved while the breakouts stay as large (win / loss 0.29).

## The samples it failed on
The time exits: 57 % of the fills. These are the trades where the price went through the band and did not return
within the bar. They carry the loss.

## Bias
None by side: long and short both lose.

## Selective use
None.

## Why it failed
**Named cause:** at a 4 h horizon on these coins, a move that reaches the predicted extreme is more often the start
of a continuation than an exhaustion. Fading it is short gamma: many small wins and few large losses, and with only
3 more hours to revert, the losses dominate.

The idea was sound as a use of a direction-free forecast. The market's intrabar behaviour is the wrong shape for it.

## Next hypotheses
1. **The opposite shape, a breakout:** go WITH a touch of the predicted extreme. This was not pre-registered and is
   motivated by this result, so it would need a forward test, not this history. Recorded as BREAKOUT.
2. **Volatility is still the asset:** the range head is a real volatility forecast. Its natural market is options
   (VOLOPT), where a forecast of realised volatility is traded against implied volatility directly.
3. **Risk use:** stops and sizes from R_hat (HLB item 3).
