# Y365ws8 (100 coins, stride 8): the wide universe adds no edge; 17q closes with E5 maker kept

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`. The rules read here:
- "Round 19", its wide half;
- "Round 17q" and its amendment (18:14 UTC, Y365ws8 stands in for Y365w, written before any of it was read).

Status: FINAL.

Runs:
- `modular-rolling-y365ws8-001`: Y365's recipe on the wide artifact (`wide365_4h_path5`, `top_coins` 100), with
  `split.train_stride` 8, `max_rows` null, epochs 40 and patience 6. Seeds 0 / 1.
- It trained from 18:11 to 20:47 UTC. The runtime was lost at about 19:00, and `run_round19c.sh` resumed it at the
  saved commit 77db821.
- Read by `read_night.sh ws8` at 20:48 into `logs_night/ws8_*`.

## Pre-registered rules
| rule | reading | verdict |
|---|---|---|
| 19 (wide): E5 maker: block CI > 0, >= 5 / 7, Calmar >= 1.14 | +0.048 % a day [block90 -0.021, +0.132], 3/7, Calmar 0.38 | **fails** |
| 19 (wide): DK20 rel maker: the same, Calmar >= 1.62 | +0.059 % a day [-0.004, +0.143], 6/7, Calmar 0.49 | **fails** |
| 17q: DK20 rel maker: CI > 0, >= 5 / 7, Calmar > the model's E5 maker (0.38) | the CI crosses 0 | **fails**; 17q is 1 of 3 (H10 only) |

**What follows:**
- The wide universe adds no edge at stride 8.
- **DK20 is not the judged maker book. E5 maker stays the adopted book**, on Y365's four seeds at stride 1.

## What the model learned
- A gross per trade of E +0.117 %, against +0.273 % (Y365s8) and +0.226 % (s8x4) on the 23 coins.
- K's selection adds nothing on the wide set: K10's gross is +0.074 %, below E's.

## Where it is right and where it fails
- E5 maker per trade by fold: +5.77 -0.50 -2.30 +3.92 -4.24 +5.23 -2.09 %. It swings by ±5 % between folds where the
  23-coin book moves by ±2 %.
- At taker every line loses: E5 -3.05 % per trade, 2/7.

## The samples it failed on
- The tails of 100 coins: the top and bottom 5 % per timestamp, about 5 coins a side, against 1-2 on the 23.
- On the wide set most of these are small coins (not counted here; the per-coin split was not run).

## Bias
- None new is read. The per-side reading was not run on this model.

## Selective use
- DK0 rel maker has the lowest drawdown of any line: 19.4 %, Calmar 0.75, but 4/7. Hold-in-band does not rescue the
  book.

## Why it failed
- **One named cause: on 100 coins the margin's tails are the small coins' idiosyncratic moves.**
  - The momentum that pays on the 23 large coins does not carry there.
  - The evidence: the gross per trade halves, and the per-fold swing doubles.
- **Not separated: the stride.** Stride 8 makes seeds unstable (round 19b).
  - A stride-1 wide model was never trained: W2w stopped at the smoke cap.
  - So "the wide universe adds no edge" holds for stride 8 only.
  - The owner (2026-12-08): stride 8 is for screening, so this is a screening fail, not a final no.

## Next hypotheses
1. Wide data used only as context: train on 100 coins, trade the 23 large coins, or a liquidity top-N per timestamp.
   This tests whether more coins teach the model, apart from what it trades.
2. The X1 features (TOP_LS, FUND) are crowding signals and may be stronger on small coins. Screen them on the wide
   set before any wide arm (`docs/results/x1-external-features-001.md`).
