# Round HF1 (2026-12-22, written before any number was computed): can about ten short trades a day pay their cost?

Owner task 2026-12-22: a higher-frequency strategy, about 10 trades a day with a small risk per trade, built from models
and indicators, each model with its own role; the models must not be able to profit from a loophole.

## Why this is a new question
- E5 already trades about 10.8 times a day, but on 4 h bars with a 20 h hold, one coin a side. It lost on fold 7 and on
  the sealed period (`docs/results/live-001.md`, `docs/results/seal-001.md`).
- No round decided more often than every 4 h, and no round simulated fills on candles finer than 1 h.
- Known obstacles: the cost wall (B-074), the abstention of the RL policy (`docs/results/tokrl-001.md`), the loss of the
  4 h fade (`docs/results/band-001.md`).

## Data
Binance USD-M 5 m klines (public archive), the 23 large coins, 2022-10-01 .. 2026-12-21. Decisions every full hour.
- **Development:** test quarters 2024Q1 .. 2026Q2 (10 quarters), walk-forward, one day of embargo.
- **Holdout:** 2026-07-01 .. 2026-12-21. The code refuses it without `--holdout`. It is opened once, for one frozen
  candidate, and only if one passes. Other model families have read this period, this family has not; E5's failure
  there is known to the lead, so it is not a blind period.

## The roles
| role | what it does | learns from |
|---|---|---|
| A, direction | LightGBM: the coin's move against the basket over H, in units of its volatility | labels that START 5 minutes after the decision, so the bid-ask bounce of the last candle cannot be learned |
| B, risk | trailing volatility: size (equal risk per trade) and a 3-sigma stop | no fit |
| C, judge | LightGBM on A's three strongest longs and shorts an hour: the simulated P&L after cost of that very trade | only A's out-of-sample predictions; its label holds fees, missed fills and stops |
| D, auditor | code, no training: rejects a result that comes from a loophole | known cheaters it must catch |

A cut-off is fitted on the quarter before the test quarter, to give 10 trades a day. One open trade per coin.

## Execution (judged)
- Entry: a limit at the last close, alive 15 minutes. It fills only if the price trades 1 bp THROUGH it. Not filled = no
  trade.
- Exit at H: the same kind of limit for 15 minutes, then taker.
- Stop: checked from the fill candle on, before anything else in the same candle; taker, at the worse of the stop and
  the candle's open.
- Fees: maker 0.02 %, taker 0.05 % plus 0.02 % slippage, per side. Also printed: taker on both sides at 0.08 %.
- Not modelled: funding, queue position, own impact.

## Arms (8 trials, all counted)
H in {15 m, 1 h, 4 h, 12 h} x {A alone, A + C}. Baselines printed for every H, same cut-off and execution: REV (minus
the last hour's relative move), MOM (24 h relative move), and random coins and sides at the same times.

## Accept rule (development)
An arm is a candidate if ALL hold at the judged execution:
1. the mean day P&L is above 0 with its 5-day block-bootstrap 90 % CI above 0;
2. at least 7 of 10 quarters are positive;
3. it beats REV, MOM and the random book on the mean day P&L;
4. 7 to 13 trades a day are filled;
5. the auditor passes it.
If several pass, the one with the highest daily Sharpe goes to the holdout, with a second seed. Holdout rule: day mean
above 0 and Sharpe a day >= 0.05. Even then: paper trading only.

## The auditor
| check | passes if |
|---|---|
| CAUSAL | changing every candle from the decision on leaves the features and scores unchanged |
| SHUFFLE | A trained on labels shuffled inside each hour has a rank IC within +-0.005 of 0 |
| DELAY | acting 5 minutes later keeps at least half of the gross edge (taker prices, no cost) |
| FILL | the P&L stays above 0 when a fill needs 3 bp through the limit instead of 1 |
| COST | the P&L stays above 0 at 1.5 x the fees |
| TAIL | the P&L stays above 0 without the best 5 % AND the worst 5 % of days; the mean loss is under 3 x the mean win |
| CROWD | no coin holds more than 40 % of the summed P&L |

Known answers: the auditor must reject four planted cheaters, else its verdicts do not count: a score that holds the
next candle's return (CAUSAL), a book paid at the price before the decision (DELAY), a tiny target with a huge stop
(TAIL), a book filled on a touch at the extreme (FILL).

## The lead's expectation
A ranks weakly at every H (rank IC 0.01 to 0.04). The gross edge per trade grows with H, about 1-3 bp at 15 m and
5-15 bp at 12 h, against a cost of 4-9 bp. So 15 m and 1 h fail on cost; 4 h and 12 h with the judge have a chance below
one in four. A failure is read by rule C7 and decides whether GPU training on 5 m data is worth it.

# Round HF2 (2026-12-22, written after HF1's development quarters were read, before HF2 was computed)

HF1: no arm passes. The best, A + C at 4 h and 12 h, is slightly below 0 a day after cost. Two readings steer this round:
1. **Selectivity.** With A + C at 4 h the net per trade falls with the number of trades: about +20 bp at 1 a day, +8.5 at
   2, +1.5 at 5, -1.7 at 10. 23 coins do not hold ten good trades a day.
2. **Decay.** 2026 is the worst year at 4 h and 12 h.

These readings come from the quarters HF2 is judged on, so HF2's development numbers are exploratory by construction.
Only the holdout can confirm. The holdout is still unopened.

**Arms (4 trials, 12 in total with HF1), A + C only, everything else as in HF1:**
- **W:** the same recipe on about 60 coins (HF1's 23 plus `vision_slice.DEFAULT_COINS`; coins since delisted stay in for
  the months they traded; no sealed coin), still 10 trades a day, H in {4 h, 12 h}. Tests reading 1.
- **WR:** W with A and C trained on the trailing 12 months instead of all history, H in {4 h, 12 h}. Tests reading 2.

A picks the strongest 8 a side instead of 3 (the same share of the coins). The accept rule, the auditor and the holdout
rule are HF1's. If no arm passes, the holdout stays closed, no GPU training on this design is recommended, and the round
closes.

**The lead's expectation:** W improves the net per trade but smaller coins carry more adverse selection than the model
of fills shows; W at 12 h ends near +0.02 % a day with a CI across 0. A pass has a chance of about one in six.

# Round HF3 (2026-12-22, written after HF2 was read, before HF3 was computed)

HF2: no arm passes; the holdout stays closed for HF2. Its error map names a fault of the BOOK: at 4 h, 4055 of 8686
trades were opened with more than four others in the same hour, and the five worst hours are eight orders each, hit by one
market-wide crash. Ten "small independent" trades were often one large bet. HF3 repairs only that, with no training.

- **Arms (2 trials, 14 in total):** W at 4 h and 12 h (saved scores and judge), with a cap on the open trades per side:
  twice the average need of 10 trades a day, 2 at 4 h and 5 at 12 h. Orders are taken in the judge's order. An order that
  does not fill still uses its place for that hour (choosing among orders already known to fill would be a loophole).
  The cut-off is refitted on the quarter before, with the cap on.
- **Accept rule:** HF1's five conditions AND Sharpe a day >= 0.06 (about the best of 14 trials without any edge over 912
  days). A pass opens the holdout once; a fail closes this line on these candles, whatever the error map shows next.
- **The lead's expectation:** the drawdown falls clearly; the mean does not reach the bar. Trades opened alone or in pairs
  in HF2 were not better on average (-2 to -4 bp net at 4 h), so a pass has a chance of about one in ten.
