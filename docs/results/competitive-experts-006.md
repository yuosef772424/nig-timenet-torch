# Competitive experts, round 7: at the real-data size and lr the experts on E5 read regime 1 with the right sign on 3 of 4 runs but still lose regime 0, and the pick carries a little regime information with the GRU (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 7" (before the numbers). The recipes of the real-data rounds (large size d_model 128, 4 layers,
lr 5e-5, batch 512, 30 epochs, best-epoch weights) trained on the E5 panel (`comp_e5.py` arms `TA0`, `TC4NB`, `GA0`, `GC4NB`: transformer
or GRU, no experts or `comp4_nobal`), seeds 0 / 1, base presets `small relative market` as in rounds 1-2. Compact numbers
`results_r7_summary.jsonl` (the first two runs came from a process that stopped on a runner bug for no-expert GRU arms, fixed in
`comp_e5.py`; the arms were re-run with the same seeds). E5 oracle rank IC: regime 0 0.140, regime 1 0.129, pooled 0.132.

| TEST, seed 0 / 1 | A0 transformer | A0 GRU | C4NB transformer | C4NB GRU |
|---|---|---|---|---|
| ratio to oracle, regime 0 | 0.82 / 0.58 | 0.63 / 0.54 | 0.17 / 0.44 | 0.03 / 0.21 |
| ratio to oracle, regime 1 | -0.37 / -0.44 | -0.44 / -0.15 | +0.13 / -0.30 | +0.31 / +0.19 |
| pooled model rank IC | -0.004 / -0.020 | -0.018 / +0.006 | +0.019 / -0.011 | +0.030 / +0.026 |
| best epoch (of 30) | 7 / 1 | 18 / 18 | 16 / 11 | 21 / 7 |
| train / val loss at best epoch | -4.30 / -3.51 (s0) | -4.38 / -3.45 | -6.25 / +0.99 | -6.11 / +2.36 |
| MI(router pick, regime), nats | - | - | 0.007 / 0.098 | 0.070 / 0.065 |
| MI(winner, regime) | - | - | 0.038 / 0.047 | 0.043 / 0.056 |
| pick = winner | - | - | 0.20 / 0.20 | 0.26 / 0.26 |
| share predicted up (realised 0.51) | 0.85 / 0.88 | 0.72 / 0.78 | 0.01 / 0.51 | 0.75 / 0.06 |

Round-1 rule (1), "competition reads the regimes" = regime-1 ratio above A0's on both seeds AND regime-0 ratio >= 0.6: regime 1 is
above A0 on all four seeds-by-trunk pairs but regime 0 is 0.03-0.44 in every run: **not passed**, as in round 1. Round-7 rule
(MI of the pick > 0.05 nats on both seeds): **GRU C4NB passes (0.070, 0.065), transformer C4NB does not (0.007, 0.098)**: a
change from round 1, where the winner-regime MI was 0.000 in every run.

## What the model learned
A0 as in round 1: it reads regime 0 (ratio 0.54-0.82) and takes the wrong sign in regime 1 (-0.15 to -0.44), so pooled IC is about 0.
The experts read regime 1 with the right sign in 3 of 4 runs (GRU on both seeds: +0.31, +0.19) and pay for it in regime 0
(0.03-0.44). The pooled IC of the GRU experts is the only one clearly above 0 (+0.030, +0.026) but its ratio to the oracle is
0.20-0.23. The router's pick has a little regime information with the GRU (0.065-0.070 nats against the 0.69 of a perfect
split) and the winner's own dependence on the regime is 0.04-0.06 nats (round 1: 0.000).

## Where it is right and where it fails
Regime 1 (the experts' gain, ratio up to +0.31) against regime 0 (their loss, 0.03-0.44 against A0's 0.54-0.82). The pick equals the
winner on 0.20-0.26 of the rows, which is the uniform 0.25 for four experts: the router still does not predict the winner.
The GRU C4NB seed 0 has regime-0 ratio 0.03: the regime it loses is nearly lost.

## The samples it failed on
Not read per row beyond the two regimes (the test table of this round is not saved).

## Bias
A0 predicts up on 0.72-0.88 of the rows (realised 0.51); the experts swing with the seed (up 0.01 / 0.51 transformer, 0.75 / 0.06
GRU): the lean is a seed effect, larger in the experts.

## Selective use
Not tried.

## Why it failed
Not "failed" in the round-1 sense on every count: the experts' sign on regime 1 and the GRU's MI are better than round 1's. What
still fails is the pre-registered claim (regime 0 is lost) and the cost: the validation loss of the experts is 1.0 .. 2.4 against
train -6.1 .. -5.8, a gap of 7-8 nats (round 1: 3.8; A0: 0.9); best epochs 7-21 of 30 show training past the best epoch only memorises. The
router still does not predict the winner (pick = winner at the uniform level), so the regime information the pick carries is a
by-product of fitting, not a reading of the market state.

## Next hypotheses
- H12 on E5 first: give the true regime as the assignment (experts per regime) and see whether the ratios reach A0's regime-0 and
  better regime 1: separates "experts cannot learn the flip" from "competition does not find it". It is the cheap decisive arm.
- H10 (soft competition, annealed temperature) with the GRU, where the pick has some regime MI to start from.
- A lower lr or fewer epochs for the experts (best epochs 7-21): not tried.

## Not verified
Two seeds, one E5 panel; MI levels 0.04-0.10 nats with two seeds are not stable (transformer 0.007 / 0.098); the effect of
changing only the size or only the lr relative to round 1 (both changed at once); no per-expert reading of E5 beyond the
shares in `results_r7_summary.jsonl`.
