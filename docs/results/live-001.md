# Round LIVE: FAIL. On the one unread unsealed period (2026-06-24 .. 2026-09-25) the deploy candidate's E5 book loses on both 8-seed draws (maker day mean -0.20 % WD, -0.07 % FULL). The bot is built, its live chain reproduces the training predictions exactly, and it ships in paper mode only; the lead recommends no money

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round LIVE".
- Written at 11:00 UTC on 2026-12-12, before anything was trained or read.
- Amendment at 11:05 UTC: logistics only.

Status: FINAL (both draws read at 11:40 UTC; `logs_live/read_live_both.txt`).

Runs (L4, stacked trainer, 8 seeds a process; `readers/run_live.sh`):
- **live7wd** (`modular-rolling-y365live7wd-001`): the WD config. Fold 7: train to 2026-06-16, test 2026-06-24 ..
  2026-09-25 (94 days after the purge), 12 949 test windows. Trained 11:03-11:12 UTC.
- **live7full** (`-y365live7full-001`): the FULL config, the same fold. Trained 11:14-11:38 UTC (best epoch 2, early
  stop at 5).
- **prod** (`-y365prod-001`): the WD config, train to 2026-09-14 (every unsealed day but a 10-day stub). It is the
  model the bot would load.

Read by `readers/live_read.py` (`logs_live/read_live7wd.txt`). Diagnostics are printed in the session; the scripts are
in the lead's scratch (rank IC and per coin breakdown).

## Pre-registered rules
E5 split book (1 long + 1 short a bar on 23 coins), hold 5, size w = clip(mean s / s, 0.2, 5), per capital.

| draw | maker day mean [block CI90] | SR / day | taker day mean | Calmar (maxDD) | verdict of the draw |
|---|---|---|---|---|---|
| WD | -0.203 % [-0.429, +0.162] | -0.129 | -0.263 % | -2.88 (25.6 %) | maker mean <= 0 |
| FULL | -0.068 % [-0.227, +0.179] | -0.048 | -0.128 % | -2.26 (11.0 %) | maker mean <= 0 |

**Verdict: FAIL** (the maker mean <= 0 on both draws). Printed only: the 16-seed ensemble of both draws, -0.279 %
[-0.512, +0.039], SR / day -0.194, taker -0.339 % [-0.572, -0.021].

FULL per month: June +0.02 %, July -4.80 %, August +3.01 %, September -4.65 %. Legs (maker): long -0.028 %
(SR -0.014), short +0.043 % (SR +0.027). Hit 0.533, win / loss 0.90.

Per month (WD, summed per-capital day P&L): June +2.31 %, July -7.87 %, August +12.15 %, September -25.64 %.

For scale, the same recipe on folds 0-6 had:
- `cs-hl-001` reader: E5 SR / day about +0.098 on WD.
- `fw-001`: raw day mean +0.189 % [+0.112, +0.290].

The fold-7 SR (-0.129) is about 2 standard errors below the folds 0-6 SR. 94 days give an SR standard error of
about 0.10.

**Parity (the bot's live chain against the saved test tables, `readers/live_parity.py`):** checked at 4
timestamps per model (live7wd and prod). Raw candles were cut at tau + 4 h and rebuilt with `build_live`, then put
through the exported seeds.
- max |d margin| <= 1.4e-5 and max |d difficulty| <= 2.3e-5.
- The long and short picks are identical at every timestamp.
- With the candles cut at tau there is no row at tau, so there is no lookahead.
- Export: every seed's test table matches within 1.2e-4, and the exported model matches the run model exactly (0.0).

**Bot checks after the round:**
- A paper cycle on Colab with the production model and real futures candles runs end to end.
- It found a partial-bar bug: at 11:35 a 3-hour 4 h bar was traded. Fixed in `trade.signals.complete_bars`.
- It found an order-rounding bug: BNB and UNI openings were skipped. Fixed in `plan_orders`.

## What the model learned
**The margin still ranks the coins, weakly.** Mean per-timestamp rank IC of the seed-mean margin against the
timestamp-centred 5-bar move, by fold:

| fold | rank IC (margin) | rank IC (mu) |
|---|---|---|
| 7 (new) | +0.019 (t 1.8) | +0.018 |
| 6 (WD stacked) | +0.013 | +0.046 |
| 5 (WD stacked) | +0.002 | +0.066 |

So the overall ranking did not break. Fold 5 made money on E5 with a margin IC of about zero, and fold 7 lost with a
higher one. E5 trades only the single top and bottom coin, and its P&L depends on those tails, not on the average
ranking.

## Where it is right and where it fails
- **By month** (rank IC): June +0.031, July +0.020, August **+0.108**, September **-0.099**. August paid and September
  lost.
- **By leg:** both legs lost (maker, per capital):

  | leg | day mean | SR / day |
  |---|---|---|
  | long | -0.135 % | -0.052 |
  | short | -0.140 % | -0.096 |

- **Hit rate and payoff:** hit 0.485, win / loss 0.98, 10.8 trades a day.
- **Against folds 5 and 6:**

  | fold | unweighted net / trade | size-weighted net / trade |
  |---|---|---|
  | 7 | -0.080 % | **+0.001 %** |
  | 6 | +0.267 % | +0.208 % |
  | 5 | +0.387 % | +0.150 % |

- **Why per capital reads worse than per trade:** the per-capital mean (-0.20 %) is more negative than the
  size-weighted trade mean (+0.001 %) because a few low-exposure days weigh heavily. The correlation of the day result
  with 1 / exposure is -0.35 on fold 7 and about 0 on folds 5 and 6.
- Every view agrees: no edge in this period.

## The samples it failed on
- **July:** a run of UNI shorts on 2026-07-01 / 02 (four consecutive cohorts) into a +10 % relative move. These are
  the four worst trades: -0.09 to -0.11 each, sized.
- **September:** the long leg lost -0.80 (summed sized P&L) while the short leg was flat (+0.015).
- **By coin:** the worst were FIL, AVAX and DOT (-0.36 to -0.39 each); the best were ADA (+0.72), XRP (+0.42) and
  UNI (+0.30) over the whole window.
- **Concentration:** the 5 % worst trades sum to about -2.0 (sized). The window's sized total is about +0.01, so the
  other 95 % of trades only earned back the tail.

## Bias
- The long leg was taken a little more often: 563 of 1015 trades.
- Short legs were sized larger: mean w 1.17 against 0.90 for longs.
- The market rose in this window: the mean 5-bar move was +0.43 %, against -0.06 % / -0.11 % on folds 5 and 6. The
  book is market neutral by construction, so the rise is a regime fact, not an exposure.

## Selective use
None. This round was the final check of a frozen candidate. No filter or book is chosen on fold 7, which is now seen.

## Why it failed
The likeliest cause is that the edge measured on folds 0-6 was partly selected. Many studies chose the recipe and the
book on those same folds, and an honest new period shows what is left.
- The evidence is that the overall ranking still holds weakly (IC +0.019), while the tails E5 trades do not pay.
  August paid and September lost, as noise around a small edge would do.
- Both draws agree. FULL lost less (-0.07 %) with a smaller drawdown (11 %), but it also lost in July and September.
- 94 days cannot separate "no edge" from "a small edge with bad luck": the CI90 of the day mean includes +0.16 %.
  But the point estimate is about zero, and the period was the cleanest test available.

## Next hypotheses
1. **SEALREAD (owner decision).** Read the sealed period (2026-10-01 .. today) once, pre-registered, as the final
   test. Read it for the frozen E5 and for one pre-registered broader book (next item). It is the only clean data
   left.
2. **A broader book: answered, FAIL** (`docs/results/bb-001.md`). B3 and B5 lose 40-80 % of E5's SR on folds 0-6
   on both draws. The edge is in the extremes.
3. **FUNDCOST.** Funding is not charged in any backtest. The fold-7 result is before funding.
4. **The bot runs in paper mode (PAPERFWD).** Its journal over the coming weeks is a further honest test of the same
   candidate.
