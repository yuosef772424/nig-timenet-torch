# Rounds CS / HL printed on 27 other models, and Round BAT (partial): the Y365 pattern holds. Keeping the "sure" half of E5 loses on 23-25 of 27 models; keeping the other half matches E5 on about half of them, with half the trades. The range head ranks the coming range on every model (IC 0.58-0.70). Under its own rules (mu, 4 h hold, taker cost) the battery calls almost every fold-seed of the four finished models "not tradable".

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, the Round CS / HL amendment (21:40 UTC: the
other models are printed and count for nothing) and Round BAT (21:34; amendment 22:00 on the restore tolerance).
Status: PRINTED, no verdict. Only Y365 was judged (`docs/results/cs-hl-001.md`: all five filters FAIL).

Run:
- `readers/run_cshl.sh` and `readers/run_bat.sh` ran on a Colab CPU runtime, 22:00-22:24 UTC on 2026-12-11. The
  runtime died at 22:24, so the battery is unfinished.
- A Sonnet helper tabulated the Drive outputs (`logs_bat/`) into
  `docs/audit/2026-12-06-mx-real-4h/cs_hl_bat_tables.md`, mechanically, without judging them.
- The lead checked three files against the table, and they matched exactly:
  - `cs_y365d.txt`: E5 0.0863, F_conf 0.0102, O_conf 0.0982, Calmar 2.59;
  - `hl_y365s8.txt`: the ensemble's high IC, the mean of the seven folds, is 0.2449;
  - `hl_y365r1s8.txt`.
- No training was done.

## Pre-registered rules
The rules are the same as Y365's: E5 split book, hold 5, maker cost.
- F_m keeps the trades on the "sure" side of the trailing 30-day median of measure m. O_m keeps the other side.
- Kept trades keep their size.
- For the other models these lines are printed only.

## What the model learned
**The uncertainty heads** (confidence, sigma, epistemic, aleatoric) do not pick out E5's paying trades on any family
of models.

The table counts models where the filtered book beats E5's SR / day, ensemble unit:

| measure | F beats E5 | O beats E5 |
|---|---|---|
| confidence | 4 / 27: j1, w1, r2s8, r2s8b | 9 / 27 |
| sigma | 2 / 27 | 10 / 27 |
| epistemic | 3 / 27 | 14 / 27 |
| aleatoric | 2 / 27 | 12 / 27 |

- Every model where F wins is a weak one: E5 SR 0.04-0.08 and Calmar at most 0.9.
- Per seed, F beats its own E5 on 0 / 8 seeds for every measure on WD and on FULL.

**The range head:**
- The predicted range (pred_high − pred_low) ranks the coming range with a mean IC of 0.65-0.70 on every model, and
  0.58 on ws8 (119 coins).
- Its IC with the risk-scaled sigma is between −0.24 and +0.17, so sigma is not a volatility forecast. This repeats
  the cs-hl-001 caveat: the HL (a) baseline was in the wrong units, and HLBASE is still open.

## Where it is right and where it fails
- **O_m is not a reliable gain either.** It beats E5 on Y365d (O_conf 0.098 against 0.086, Calmar 2.59 against 2.02)
  and on ADDSTDRMS (all four measures; 3 / 3 seeds).
- It loses on the three strongest ensembles:

  | model | O_conf | E5 |
  |---|---|---|
  | WD | 0.087 | 0.098 |
  | FULL | 0.075 | 0.087 |
  | S8 | 0.083 | 0.118 |

- What O_m does every time is keep about half the trades at an SR close to E5's. That matters at taker cost (idea
  OCONF).
- **F_asym** (the predicted high / low lean to the trade's side) beats E5 on 12 of 26 models, a coin flip.
- **The battery** (four complete models, 14 fold-seeds each, BEST line per fold-seed):

  | model | BEST Sharpe range | tradable (> 0.10) | "marginal" |
  |---|---|---|---|
  | y365c | −0.081 to +0.046 | 0 | 0 |
  | s8b | −0.075 to +0.063 | 0 | 2 |
  | h10 | −0.069 to +0.108 | 1 (fold 1 seed 0) | 0 |
  | h20 | −0.102 to +0.063 | 0 | 1 |

  The battery reads mu at a 4 h hold and taker cost 0.0016. It does not test the E5 book (decision margin, hold 5,
  maker), so its "not tradable" is about mu, not about E5. This gap is idea BATSPLIT.

## The samples it failed on
These are not read per sample; this round is printed only. On Y365d, the per-tercile lines show the cs-hl-001
pattern: the top-confidence tercile has the highest hit rate in 5 of 7 folds (0.50-0.56) and the lowest win / loss
in 6 of 7 (0.69-0.97).

## Bias
**Identical high / low heads across decision-loss variants.** The HL part (a) lines are byte-identical for
s8 / r1s8 / r2s8 and for w1 / w2 / w3: same seeds and data, different decision loss.
- So the decision loss reaches neither the high / low towers nor what feeds them. This is consistent with the branch
  isolation built in the TR step.
- Their E5 books differ, so the outputs were not copied.

## Selective use
None is proposed. The selective-use reading was Round CS on Y365 (FAIL).

## Why it failed
Same cause as cs-hl-001. The heads were trained on calibration of the close and the direction, while E5's payoff lives
in the larger moves, where the model is less sure. Nothing in the 27 models contradicts it.

**Battery failures, and their causes:**
- `y365s8`: the restore diff of 1.14e-3 was above the 1e-3 tolerance (CPU restore). The pre-registered CPU tolerance
  of 1e-2 fixes it on rerun. ws8 showed 1.30e-3 and is covered the same way.
- `y365xes8` and `xes8b`: `train/fold_001_seed_0/ckpt` and `train/fold_005_seed_2/ckpt` record a best epoch but have
  no `best.pt`.
  - The trainer writes `best.pt` before `checkpoint.pt`, each atomically. So the likely cause is a Drive sync lost
    when a runtime died. This is not verified (idea CKPTSYNC).
  - xes8b's other fold-seeds ran until that point.
- **CS / HL inputs:**
  - `cs_l128.txt` is empty and `hl_l128.txt` has headers only: l128 has no readable output.
  - `y365x1s8` is missing `fold_001_seed_1/test_table.parquet`.
  - `y365wstd` is missing `fold_002_seed_0/panel_frame_test.parquet`. Both are incomplete studies.

## Next hypotheses
1. **SZRANGE (book, CPU minutes).** Size E5 by the predicted range instead of exp(difficulty): w ∝ 1 / predicted range,
   or as a stop distance. The range head is the one head with a strong, stable signal, and today's size uses a
   different head. Judge it like Round SZ, on e8 and WD.
2. **OCONF (book).** O_conf at taker cost against E5 at taker: half the trades at about the same gross SR. Already
   item 2 of cs-hl-001; it still needs pre-registration.
3. **BATSPLIT.** Give the battery the decision-margin book, so that the battery judges what is used.
4. **CKPTSYNC (code).** Check on resume that `best.pt` exists whenever the checkpoint records a best epoch, and stop at
   resume rather than at restore. Also check Drive for `best.pt.tmp` in the two folders.
5. **Finish BAT on a new runtime** (`P=2 THREADS=4 bash readers/run_bat.sh`). Finished fold-seeds are skipped. xes8 and
   xes8b need a skip for the two broken fold-seeds.
