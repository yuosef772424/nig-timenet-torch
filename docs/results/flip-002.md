# Flip rounds 2-4: the mirror is right; what the symmetrised mean loses is the volatility effect, a real mirror-invariant signal; the mirror's tails are refuted on VAL; harder or softer large-move losses do not help (a look, rule C5)

Pre-registration `docs/audit/2026-12-17-flip/PREREGISTERED.md` rounds 2-4 (each written before its numbers). Raw:
`check2_results.jsonl` (round 2), `rounds34_results.jsonl`. Same model and split as `flip-001.md`, Colab L4.

## Results

Round 2 (new seeds 3-5, arms A / R), the agreement corr(mu, -mu(mirror)) on TEST under one change at a time, change
against the full mirror per seed-arm (A3 A4 A5 R3 R4 R5):
- full mirror: +0.18 +0.14 +0.23 -0.12 +0.38 -0.06 (absolute agreement);
- leaving a mirrored feature unmirrored LOWERS the agreement for close (-0.08 .. -0.42), RSI_14 (-0.27 .. -0.64),
  POS_50, SUPERT_STRETCH_10 and MOM_ORTH_NATR: their mirrors are right and needed;
- reflecting NATR_14 as well RAISES it by +0.26 .. +0.64 on 6 of 6 (the only change past +0.10 on 5 of 6);
- every other kept feature: below +0.10 on at least 4 of 6.
Tails on VAL (top / bottom 10 %): the negated mirror beats the plain model on 1 of 6 (R4); on TEST on 5 of 6.

Round 3 (seeds 0-2, relative label): symmetrised IC RB (beta-NLL 1) 0.039 / 0.039 / 0.039, RC (label clipped at 5 %)
0.043 / 0.043 / 0.042, against R 0.0425 / 0.0436 / 0.0425; plain IC RB 0.049-0.053, RC 0.052, R 0.050-0.052.

Round 4 (seeds 0-2, A and R): `odd_plus_xs_even` = the odd part plus the even part minus its timestamp mean: IC equal
to the plain IC on every run (0.0493-0.0564), up-share 0.54-0.58 against 0.48-0.49 (|lean| 0.06-0.10); the
`even_xs` part alone ranks with IC 0.026-0.031 on every run.

Against the rules: round 2 names NATR_14; H2 (the tails) is refuted on VAL (1 of 6, needed 5); round 3: neither RB nor
RC improves on R's symmetrised IC (RB below on 3 of 3, RC on 2 of 3); round 4 passes its rule (IC = plain, |lean| <=
0.10 on every seed) but the lean it leaves is near the limit and the IC result is by construction (next section).

## What the model learned
Two parts that the mirror separates. The ODD part (changes sign with the mirror; RSI, price position, trend stretch,
momentum) ranks with IC about 0.043; the EVEN part (the same for a chart and its mirror) ranks with IC about 0.03 and
moves with NATR_14: the low-volatility effect already seen in the lab (IDEAS LOWVOL). Together 0.050-0.056.

## Where it is right and where it fails
The symmetrised mean keeps only the odd part, so it loses the volatility ranking: that is flip-001's IC loss. The
mirror's better TEST tails (flip-001) do not hold on VAL: a period effect of the TEST half-year, not a property.

## The samples it failed on
Not read row by row.

## Bias
The lean is the even part's timestamp level plus the odd part's; removing the even part's level (round 4) keeps a lean
of 0.06-0.10. Note that a per-timestamp shift never changes a within-timestamp rank IC, so round 4's equal IC is
automatic: the lean it removes is a level, and no ranking is lost or gained by it.

## Selective use
Not tried.

## Why it failed
The mirror itself is correct (unmirroring any reflected feature lowers the agreement). The symmetrised mean fails the
skill rule because a real signal of the market is mirror-INVARIANT (volatile coins underperform, calm coins outperform:
the same on a chart and its mirror), and (mu - mu(mirror)) / 2 cancels it with the lean. The large-move softening of
the loss is not the cause (RB / RC change nothing for the better).

## Next hypotheses
- H1: training with mirrored samples (FLIPTRAIN) would also teach the model that volatility has no sign, so it would
  lose the same 0.03: predicted harmful; do not run unless the even part is given to the model as its own input /
  head. Refuted if a mirror-augmented model keeps IC >= 0.050.
- H2 (a decomposed model): one head for the odd part (trained on the label with mirrored samples) and one for the even
  part (trained on the cross-section-demeaned label, no mirror), summed: the lean of the odd head is 0 by construction
  and the even head carries no level. Refuted if the sum's IC is below the plain model's.
- H3: the owner's "flip the directions / make them one direction" (orient every window so its recent move is up):
  the same as H1 for the even part (a volatility effect has no direction to orient), so it would lose it too.

## Not verified
The walk-forward; day-block CIs; the GRU trunk; a mirror of the volume features (kept: their mirror is not defined).
