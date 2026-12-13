# FACTATTR + EDGEDECAY: E5 had its own edge (alpha 67 % of its mean, t 3.0) with no fading through mid 2026; it broke at once in August-September 2026, first in its own alpha, then momentum broke too

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Rounds FACTATTR and EDGEDECAY" (commit 2a1b4ef,
before either was computed).
Status: FINAL. FACTATTR: OWN EDGE. EDGEDECAY: BREAK (E5 and MOM).

Runs:
- `readers/factattr.py` (commits 68265b0, 8f5cc4e: the trend's day index fixed after a crash on the first run, before any
  verdict printed), written and run by the Sonnet agent on the Colab CPU, reviewed by the lead.
  - Its Newey-West t equals statsmodels HAC (5 lags) to rtol 1e-6 (the test ran on Colab).
  - Output: `$D/logs_live/factattr.txt`.
- The sealed rows were rebuilt with `readers/seal.py` (the first run's parquet was on a dead runtime's disk). Its output
  is byte-identical to `logs_live/seal.txt`; the parquet is now `$D/logs_live/sealed_rows.parquet`.
- Rows: WD folds 0-6 (1218 days), fold 7 (94), sealed (72); no overlapping days.

## Pre-registered rules
FACTATTR, E5 maker day P&L on [1, MOM, ACT] (factor books at cost 0), Newey-West t:

| period | days | alpha / day (t) | beta MOM (t) | beta ACT (t) | R2 | E5 mean | alpha share |
|---|---|---|---|---|---|---|---|
| folds 0-6 | 1218 | **+0.154 % (+2.98)** | +0.53 (+9.0) | +0.21 (+2.8) | 0.29 | +0.230 % | **67 %** |
| fold 7 | 94 | -0.265 % (-1.57) | +0.51 (+5.1) | +0.15 (+1.6) | 0.40 | -0.203 % | |
| sealed | 72 | -0.262 % (-1.65) | +0.32 (+3.0) | -0.27 (-1.7) | 0.16 | -0.347 % | |

- **Verdict: OWN EDGE** (alpha >= 50 % of the mean and t >= 2).
- Per fold the alpha is positive in 6 of 7 folds (fold 1: -0.03 %); its t is below 2 in each fold alone.
- With the folds 0-6 betas held fixed, the factors explain:
  - fold 7: **-35 %** of the loss (the factors earned +0.072 % a day there; E5 lost on its own);
  - sealed: **+97 %** (MOM -0.274 %, ACT -0.064 % against E5 -0.347 %);
  - both: 40 %.

EDGEDECAY:

| book | folds 0-6 trend (per day, per year) | NW t | fresh mean (166 days) | 5th pct of 1053 windows of 166 days | windows <= fresh | verdict |
|---|---|---|---|---|---|---|
| E5 | +0.079 % | +1.43 | -0.265 % | +0.022 % | **0.000** | **BREAK** |
| MOM | +0.015 % | +0.26 | -0.176 % | -0.167 % | 0.043 | BREAK |

Rolling 90-day SR / day at month ends (from the file):

| month end | E5 | MOM |
|---|---|---|
| 2025-04 / 05 (fold 4, the only earlier dip) | -0.089 / -0.077 | -0.079 / -0.157 |
| 2026-05 | +0.260 | +0.096 |
| 2026-06 | +0.202 | +0.183 |
| 2026-07 | +0.160 | +0.162 |
| 2026-08 | +0.040 | +0.128 |
| 2026-09 (fold 7 end) | **-0.138** | +0.043 |
| 2026-10 | -0.164 | **-0.120** |
| 2026-11 | -0.266 | -0.232 |
| 2026-12-11 | -0.257 | -0.209 |

## What the model learned
- **It had more than momentum.** Two thirds of E5's folds 0-6 mean is alpha beyond a 24 h momentum book and an activity
  book. It rides momentum (beta 0.53, the strongest single term), but momentum is the smaller part of the money.
- **The edge did not fade.** Its trend over 2023 to mid 2026 is upward, not down. The rolling SR stood at +0.16 to
  +0.26 in May-July 2026, as high as ever.

## Where it is right and where it fails
- Right: every 166-day stretch of the 3.5-year history had a mean above -0.27 % a day; the worst 5 % were still above
  +0.02 %.
- Fails: the 166 fresh days are worse than every one of those 1053 stretches. Even fold 4 (the 2025 dip) did not come
  near.

## The samples it failed on
Two different failures, in sequence:
1. **August-September 2026 (fold 7):** the model's own alpha broke (-0.27 % a day) while momentum still paid
   (MOM rolling SR +0.13 in August, +0.04 in September). The fixed-beta factors would have earned +0.07 % a day.
2. **October-December (sealed):** momentum itself reversed (MOM rolling SR -0.12 to -0.23); E5's momentum beta turned
   that into 97 % of its loss. The alpha there, with the old betas, is about 0.

## Bias
- One episode: 166 fresh days, one break. "Unprecedented" is against 3.5 years of 23 large coins, not against crypto
  history.
- The ACT book is a crude activity factor; a better factor set (size, liquidity, beta to BTC) could take more of the
  alpha. The alpha share is an upper bound on what the model owns.

## Selective use
Nothing to select from this reading. It does say that a momentum overlay or hedge (REV) would have saved the sealed
period but not fold 7.

## Why it failed
**One named cause: a break in the market around August 2026, which none of the history resembles, first of the
model's own cross-sectional alpha and then of momentum.** It is not a decay (the trend was up), not selection (Round
PBO), and not the model's age (Round AGEDECAY: FLAT, `agedecay-001.md`).

## Next hypotheses
1. **BREAKDESC** (CPU minutes): describe what changed in the market from August 2026: cross-sectional dispersion, the
   mean pairwise correlation of the coins, BTC's trend and volatility, the funding level, against fold 4 and the rest.
   If one causal state variable separates the break (and fold 4) from the good stretches, a pre-registered "trade only
   in known states" gate is the next arm; judged forward only.
2. **The paper journal (PAPERFWD) now matters most:** it is the only source of days after the break.
3. **The field:** whether the break hit the wider universe too needs the 119 coins' candles from June 2026 on.
