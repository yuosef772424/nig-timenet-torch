# ALPHAATTR: E5's "own edge" was mostly its long leg buying the top-momentum coin, with a few alt rallies (ICP, XLM, XRP, INJ, DOGE) carrying 73 % of the history; the break is spread over many coins (DIFFUSE)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round ALPHAATTR" (commit fa7c93f, before it
was computed).
Status: FINAL. DIFFUSE.

Runs: `readers/alphaattr.py` (commit 96f22ad), written and run by a new Sonnet agent on the Colab CPU, reviewed by the
lead. Output: `$D/logs_live/alphaattr.txt`. Trades: GOOD 12982, FOLD7 1011, SEALED 813. A trade's P&L is unsized:
side x the timestamp-centred 5-bar move - 0.0004.

## Pre-registered rules
- Top 5 coins by GOOD summed P&L: ICP, XLM, XRP, INJ, DOGE. They hold **73.0 %** of GOOD's sum (+2641 %).
- Their share of the FOLD7 + SEALED loss (-444 %): **40.2 %** (-178 %).
- **Verdict: DIFFUSE** (the 60 % bar is met on GOOD but not on the loss).

## What the model learned
- **The long leg is the edge.** Longs hold 89.5 % of GOOD's summed P&L (+0.33 % a trade against +0.05 % for shorts).
- **It buys strength.** 4523 of the 7187 GOOD longs are in the top momentum decile of their timestamp (88 % of all
  trades are on the momentum side). Those top-decile longs made +0.36 % a trade.
- **The money came from a few large alt rallies.** The long legs of ICP (+544 %), XLM (+482 %), XRP (+387 %), INJ
  (+297 %) and DOGE (+211 %) are most of the history. Per trade: ICP +2.45 %, XLM +1.99 %, XRP +1.03 %.
- **The size multiplier pointed at them.** The largest size tercile (exp(difficulty), the model's own risk view) made
  +0.41 % a trade in GOOD against +0.06 / +0.14 % for the others.
- This is a nonlinear momentum bet: long the single strongest coin, sized up when the model expects a big move. The
  linear momentum factor of Round FACTATTR does not capture "the top one of 23 at a time", which is why FACTATTR called
  two thirds of the mean alpha.

## Where it is right and where it fails
| | GOOD | FOLD7 | SEALED |
|---|---|---|---|
| long, mean a trade | +0.33 % | -0.13 % | -0.79 % |
| short, mean a trade | +0.05 % | -0.02 % | -0.06 % |
| top-decile momentum longs | +0.36 % | +0.00 % | -1.18 % |
| largest size tercile | +0.41 % | -0.47 % | -1.20 % |

## The samples it failed on
- SEALED: INJ (-132 %, both legs), NEAR long (-107 %, 43 trades at -2.49 %), XMR long (-66 %), ICP (-50 %), FIL short
  (-34 %).
- FOLD7: FIL long (-63 %, 15 trades at -4.2 %), AVAX (-44 %), DOT (-42 %).
- The break hits the same kind of trade everywhere: long the coin that has just run, sized up. It now reverses.

## Bias
- Unsized P&L: the per-capital book weights by size and splits capital per bar, so the shares differ from the book's.
  The direction of every finding is the same in the size-tercile table.
- The rallies are few: five coins over 3.5 years. The history's edge rests on a handful of episodes.

## Selective use
Nothing to select. A "skip the top-momentum long" rule would have cut the sealed loss and also most of the history's
profit; it is not proposed.

## Why it failed
**One named cause: the model learned to buy the strongest alt and size it up, a bet that paid through a few large alt
rallies in 2023-2026 and turns to a loss when strong coins reverse (August 2026 on).** The edge was real in the sense
of FACTATTR (beyond a linear momentum factor), but it was one kind of bet, carried by few episodes.

## Next hypotheses
1. **TAILDEP** (CPU minutes): E5's GOOD mean without its best 1 % / 5 % of trades, and without the five rally coins.
   If the edge vanishes, the history's Sharpe was a lottery on alt rallies, and DSR's verdict is the right one.
2. **The lab** (`lab/`, owner 2026-12-12): try models that do not lean on top-decile momentum (ranking losses, the
   reversal side, horizons 1 / 20) and compare their fold profile with E5's.
3. Forward: the paper journal shows whether strong coins keep reversing.
