# Round TRIO: sizing by the predicted range adds nothing over E5's own size; the model beats the model-free baselines on folds 0-6; funding costs about 3 % of the profit

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round TRIO", written 12:01 UTC on
2026-12-12 before any of it was computed.

Status: FINAL.

Reader: `readers/trio.py`; output on Drive at `logs_live/trio.txt`. Book only.

## Pre-registered rules
Folds 0-6, both 8-seed draws, maker per capital unless marked:

| line | e8 day mean | e8 SR / day | e8 Calmar | e8 folds > 0 | WD day mean | WD SR / day | WD Calmar | WD folds > 0 |
|---|---|---|---|---|---|---|---|---|
| E5 | +0.162 % | 0.0662 | 1.81 | 6/7 | +0.230 % | 0.1010 | 3.08 | 7/7 |
| SZR (size by range) | +0.173 % | 0.0661 | 2.07 | 6/7 | +0.231 % | 0.0988 | 3.15 | 7/7 |
| E5eq (E5 sides, w = 1) | +0.155 % | 0.0643 | 1.40 | 5/7 | +0.227 % | 0.0957 | 2.30 | 5/7 |
| MOM1 (no model) | +0.060 % | 0.0316 | 0.30 | 5/7 | same | same | same | same |
| REV1 (no model) | -0.140 % | -0.0737 | -0.29 | 2/7 | same | same | same | same |
| E5 + funding | +0.158 % | 0.0644 | 1.76 | 6/7 | +0.226 % | 0.0991 | 3.05 | 7/7 |

**Verdicts:**
- **A. SZR: FAIL by the letter.** Its SR is below E5's on both draws, by 0.0001 and 0.002, so it is a tie. Calmar
  is a little higher. It brings no increment, so the sealed read used E5's size.
- **B. BASE: MODEL ADDS.** E5eq beats max(MOM1, REV1) + 0.02 on both draws (0.064 and 0.096 against 0.052).
- **C. FUND: FUND-OK.** Funding costs -0.004 % a day, against +0.16 to +0.23 %, about 3 %.

Printed only, fold 7 (WD): E5 -0.203 %, SZR -0.167 %, E5eq -0.194 %, MOM1 +0.048 %, REV1 -0.128 %, funding
-0.011 % a day.

## What the model learned
Two things:
- The margin's day P&L moves with plain momentum: its correlation with MOM1 is +0.43 on e8 and +0.52 on WD (+0.62
  on fold 7).
- But on folds 0-6 the model does much better than momentum (SR about 2-3 times higher), so on those folds it is not
  only momentum.

## Where it is right and where it fails
The model's own size already plays the role of a volatility scale. The range head, whose IC is strong, adds no
information to it.

## The samples it failed on
None new. Round SEAL reads the failure (`docs/results/seal-001.md`).

## Bias
None new.

## Selective use
None.

## Why it failed
A failed because exp(difficulty) and the predicted range are two measures of the same thing: how far the coin moves.

## Next hypotheses
See `docs/results/seal-001.md`.
