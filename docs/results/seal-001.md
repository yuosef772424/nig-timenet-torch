# Round SEAL: FAIL. On the sealed period (2026-10-01 .. 2026-12-11) the frozen production E5 book lost 0.35 % a day (CI90 entirely below zero, every month negative). Its long leg bought the coin that had just risen most, and those coins reversed

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round SEAL". It was written 12:01 UTC on
2026-12-12, after the owner's decision to read the sealed period (O-6 / F4), and before any data from 2026-10-01
onward was looked at.

Status: FINAL. The sealed period is now read once and is ordinary data from here on.

Reader: `readers/seal.py`; output on Drive at `logs_live/seal.txt`.
- **Model:** the frozen production ensemble the bot loads (`live_model/prod`: 8 WD seeds, train to 2026-09-14).
- **Chain:** the bot's own chain (futures klines API -> `complete_bars` -> `build_live`).

Diagnostics: `readers/diag_regime.py` (`logs_live/diag_regime.txt`).

## Pre-registered rules
Checks, printed before any sealed number:
1. The forward return as computed matches `edge.fwd` of fold 7 (3 335 rows): max |diff| 6.5e-9. Passed.
2. The prod margins from the API candles match the saved stub test table (529 rows): max |diff| 1.4e-5. Passed.
3. Printed only: the funding from the API matches the files to 2026-11-25 (4e-19).

Sealed rows: 2026-10-01 04:00 .. 2026-12-11 16:00, 430 bars, 813 E5 trades.

| line | day mean [block CI90] | SR / day | Calmar (maxDD) |
|---|---|---|---|
| **E5 maker + funding (judged)** | **-0.349 % [-0.616, -0.068]** | **-0.218** | -4.81 (26.4 %) |
| E5 maker | -0.347 % | -0.217 | -4.81 (26.4 %) |
| E5 taker + funding | -0.409 % | -0.256 | -4.88 (30.6 %) |
| MOM1 maker + funding (printed) | -0.562 % | -0.365 | -4.53 (45.3 %) |
| REV1 maker + funding (printed) | +0.482 % | +0.313 | 28.9 (6.1 %) |

E5 per month: October -13.1 %, November -7.4 %, December (11 days) -4.6 %.

**Verdict: FAIL** (the maker + funding mean <= 0). As pre-registered: no money, the E5 line is closed as deployed,
and the next work is the overfitting audit and the ideas register.

The three honest out-of-sample reads now agree:

| period | E5 maker day mean |
|---|---|
| fold 7 (WD) | -0.20 % |
| fold 7 (FULL) | -0.07 % |
| sealed (prod) | -0.35 % |

## What the model learned
- **The ranking still holds a little; the tails do not pay.** The mean monthly rank IC of the margin is +0.015 on
  the sealed rows, against -0.004 on folds 0-6 and +0.001 on fold 7. Yet the extremes E5 trades lost.
- **E5's picks are mostly momentum picks.** 84 % of the sealed trades are on the side of the coin's trailing 24 h
  move, relative to the cross-section. E5 longs the coin that rose most and shorts the one that fell most.

## Where it is right and where it fails
- **By leg** (unsized, centred 5-bar move per trade):
  - long: 430 trades, mean **-0.75 %**;
  - short: 383 trades, mean -0.02 %.

  The whole loss is in the long leg.
- **Long bias:** the top margin is > 0 at every sealed bar, and the mean margin is +0.063, so E5 always holds a
  long. It is short only when some margin is < 0.
- **Momentum IC by period** (rank IC of the trailing 24 h return with the next 5-bar centred move, mean of months):

  | period | mean monthly IC | months with IC < 0 |
  |---|---|---|
  | folds 0-6 | -0.031 | 31 of 41 |
  | fold 7 | +0.010 | 1 of 4 |
  | sealed | **-0.080** | 3 of 3 (Oct -0.086, Nov -0.047, Dec -0.107) |

  On average, 4 h crypto has been a reversal market all along. The sealed months are strong but not
  unprecedented: 2023-01 was -0.107, 2024-03 -0.098, 2025-03 -0.087.

## The samples it failed on
- **By coin** (unsized sum of centred P&L): INJ -130 %, NEAR -103 %, ICP -47 %, XMR -45 %. The best were OP +32 %,
  DOT +22 % and TRX +17 %.
- The losses are concentrated on a few coins that the model longed repeatedly after a run-up.

## Bias
- A structural long bias: there is always a long and not always a short.
- The picks are momentum-aligned (84 %).

## Selective use
None. REV1's +0.48 % a day is a sealed-period observation of a book that lost on folds 0-6 (-0.14 % a day, 2 of 7
folds). Adopting it now would be selection on the one clean period. It is not adopted.

## Why it failed
**Named cause:** E5's long leg is a tail-momentum bet. It buys the coin with the strongest recent run. In 2023 to
mid-2026 the extreme winners tended to keep going in the next 20 h (MOM1 +0.06 % a day), even though the average
coin reverted (momentum IC -0.03). In the sealed period the extreme winners reverted as hard as the rest: the
momentum IC was -0.08, and the long leg lost 0.75 % a trade.
- What a regime explanation still leaves open: fold 7 had mild momentum (MOM1 +0.05 %) and E5 still lost there. So
  the momentum tilt is a cause on the sealed rows, not the whole story.
- The other part is selection. The edge measured on folds 0-6 was the best of many studies on those folds, and
  three honest reads now show none of it (DSRPBO measures how much).

## Next hypotheses
1. **DSRPBO (CPU, first).** The deflated Sharpe and the probability of backtest overfitting of E5 over the whole
   research history. If PBO is high, stop tuning on folds 0-6 for good.
2. **FACTATTR (CPU).** How much of E5 on folds 0-6 is a known factor (momentum or reversal at 1-6 bars, dollar
   volume)? If most of it is, the network adds little beyond a factor bet.
3. **REGIME, judged forward only.** A causal switch between momentum and reversal books by the trailing
   cross-sectional IC of ret_1d. It must be pre-registered and judged on the paper journal from now on, because no
   clean history is left. (The idea is the lead's; the sealed result motivated it and cannot test it.)
4. **Paper mode keeps running** (PAPERFWD): every new day is clean data for whatever is pre-registered next.
5. **No more GPU training for now:** the bottleneck is clean evidence, not models.
