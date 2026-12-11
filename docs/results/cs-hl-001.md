# Rounds CS / HL on Y365: keeping the confident / low-sigma half of E5's trades FAILS on all four measures (the seeds agree); the edge sits in the LOW-confidence trades, which win less often but win bigger. The high / low heads rank the coming range (IC about 0.7) but do not help E5 (F_asym FAILS)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round CS", "Round HL" and the amendment after
them (21:34-21:40 UTC, before any of it was computed); four verdicts.
Status: FINAL for Y365. The printed lines for the other models and Round BAT (the battery) follow in their own notes.

Run:
- `readers/cs_heads.py` and `hl_heads.py` (written by a Sonnet helper and reviewed by the lead) were run by
  `readers/run_cshl.sh` on T4d's CPU, 21:45-21:51 UTC.
- Inputs: Y365's four seeds (`modular-rolling-y365-001` seeds 0 / 1, `-y365b-001` seeds 2 / 3), 7 folds, TEST. No
  training.
- Outputs: `logs_bat/cs_y365.txt` and `hl_y365.txt`.

## Pre-registered rules
E5 split book, hold 5, maker. F_m keeps a trade when m is on its kept side of the trailing 30-day median of m over the
book's trades. Kept trades keep their size. Ensemble = the four-seed mean margin and the four-seed mean measure.
Bar: ensemble SR / day >= E5 + 0.010 = 0.0856, and >= 3 of 4 seeds' own F_m above their own E5.

| filter (kept side) | ensemble SR / day, Calmar, folds > 0 | seeds whose F beats their E5 | verdict |
|---|---|---|---|
| E5 (reference) | 0.0756, 1.77, 7/7 | - | - |
| F_confidence (high) | 0.0274, 0.40, 5/7 | 0 / 4 | **FAIL** |
| F_sigma (low) | 0.0467, 0.98, 5/7 | 0 / 4 | **FAIL** |
| F_epistemic (low) | 0.0466, 0.91, 5/7 | 0 / 4 | **FAIL** |
| F_aleatoric (low) | 0.0439, 0.97, 5/7 | 0 / 4 | **FAIL** |
| F_asym (HL b: pred_high + pred_low leans to the side) | 0.0693, 1.40, 6/7 | 0 / 4 | **FAIL** |

Five measures were tried, and none is near the bar.

## What the model learned
**The opposite halves keep nearly all of E5's edge with half its trades** (printed, counted for nothing):

| opposite filter | ensemble SR / day | Calmar | folds > 0 |
|---|---|---|---|
| O_confidence (keep LOW confidence) | 0.0765 | 1.88 | 7/7 |
| O_sigma (keep HIGH sigma) | 0.0684 | 1.68 | 6/7 |
| O_epistemic | 0.0693 | 1.67 | 7/7 |
| O_aleatoric | 0.0685 | 1.74 | 7/7 |

The same holds on each seed: O_confidence's SR is 0.065 / 0.076 / 0.078 / 0.078 against F's 0.043 / 0.000 / 0.014 /
0.013.

**Why: confidence predicts being right, not being paid.** E5 trades by tercile of confidence, per fold:
- **Hit rate rises with confidence.** The top tercile has the highest hit rate in 4 of 7 folds and ties in a fifth
  (top tercile: 0.546, 0.525, 0.569, 0.568, 0.512, 0.513, 0.505).
- **The win / loss ratio falls with confidence.** In the top tercile it is 0.78-0.94; in the bottom tercile it is
  1.01-1.43.
- So the confident trades are right more often, but win small and lose big, and their net is about 0. The
  low-confidence trades are right less often but win big, and they carry the folds the book makes most on:
  - fold 3: T1 +0.758 % a trade;
  - fold 4: T1 +0.536 % a trade, while T2 and T3 lose.
- This is the owner's rule seen from inside the model: a hit rate is not the goal, the win / loss ratio is. The
  confidence head was trained to be calibrated on direction (`confidence_calibration`), and it does exactly that.

**Sigma is not monotone.** The middle tercile is the steadiest: positive in 6 of 7 folds, with the block CI above 0 in
folds 1, 2, 5 and 6. The top tercile holds the large tail wins of folds 3 / 4 (+0.736 %, +0.492 % a trade). The bottom
tercile (calm) is below the middle one in 6 of 7 folds.

**The sizing works against the edge.** E5 sizes a trade by w = clip(mean(s) / s, 0.2, 5): calm rows get more capital.
The edge, though, is in the uncertain and volatile rows.

## Where it is right and where it fails
- The IC of mu by decile of confidence or of sigma shows no steady pattern across folds (between -0.09 and +0.18). The
  ranking power of mu does not depend on the heads.
- What changes across the terciles is the size of the payoff, not the ranking.

**HL (a), the high / low heads, printed:**
- Per-timestamp rank IC of pred_high with the realised high is 0.28-0.33; of pred_low with the realised low 0.34-0.43;
  of the predicted range with the realised range 0.66-0.74, on 7/7 folds and every seed.
- The pre-registered baseline (sigma against the realised range) scored -0.31 to -0.01, so "range beats sigma 7/7".
- **That baseline is not valid.** sigma is the sd of the risk-scaled relative close target (`target_options.close`
  relative + risk_scaled), not a raw volatility. The heads' IC of about 0.7 may be mostly volatility persistence. A
  fair baseline (the trailing realised range of the coin) is a hypothesis below.

## The samples it failed on
- F_confidence loses most on folds 4-5 (-0.28 % / -0.33 % on the ensemble). There the low-confidence trades were the
  winners (fold 4 T1 +0.536 % a trade).
- F_asym loses fold 5 (-0.61 %), where O_asym makes +1.65 %.

## Bias
- The bar is a split at the median, so every F / O book holds about half the trades.
  - SR / day is not invariant to halving the trades: the day variance changes.
  - The O books' SR being about E5's means the low-confidence half alone is as good per unit of risk as the whole
    book.
- The tercile table and the opposite books were read after the F books had failed. They explain the failure; they are
  not a result.
- The HL (a) baseline was mis-specified before the run, as noted above.

## Selective use
This round was the selective-use reading. The rules (median thresholds on the trailing 30 days) were causal and fixed
before TEST was read; five were tried; none passes.

## Why it failed
The heads were trained to be calibrated on the close regression and the direction. E5's profit comes from the size of
the move on the trades it takes, which is larger where the model is less sure. Filtering toward "sure" filters toward
small moves that do not pay the cost.

## Next hypotheses
1. **Sizing toward the payoff, not away from risk (no training).** E5 with w = 1 (unit) and with w increasing in sigma
   or in 1 - confidence, against today's w = mean(s) / s, at equal gross capital. This is a book change only, so it
   would be judged on the four seeds and on e8 / WD. The question is whether the inverse sizing raises SR / day by more
   than the eight-seed spread.
2. **O_confidence as a book (printed today, to be pre-registered):** about E5's SR with half the trades, which halves
   the cost and the turnover. Judged at taker cost, where halving the trades matters most.
3. **A training target that matches the payoff** (V-REx / the day loss, or a confidence head trained on "was the trade
   paid after cost" instead of "was the direction right"). Training waits for the owner.
4. **HL (a) with a fair baseline:** the trailing realised range of the coin against the realised range, per timestamp.
   If the heads beat it, they carry information beyond persistence (a use: limit orders, read in the battery).
