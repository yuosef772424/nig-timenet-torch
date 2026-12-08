# Gates of the modular model against the reference (N11, rule C6; Colab T4, 2026-12-06)

Jobs `modular-gates-001` (modular, presets `gru`, `difficulty`) and `modular-gates-ref-001` (nig_timenet_v2, encoder
gru), commit 375d795 / 714c9f0 (no model change between them), seeds 0 / 1 / 2. The E3 slice comes from the 4 h
artifact `preprocessing_output_1`. Selection: `val_rank_ic_reg`. Reports are under
`MyDrive/nig_timenet_runs/<job>/out/gate_report.{json,md}`. Both FAIL. The reference had never been gated before (G3r).

Blocking checks that fail in either (verdict per seed 0 / 1 / 2; f fail, w warn, p pass):

| env, gate, check | modular | reference |
|---|---|---|
| E1-E3 A5 head gradient share into the trunk | f on every env, start and end (class heads < 0.02, e.g. close_class 0.006-0.02) | p everywhere |
| E1-E3 A6 pairwise gradient cosine (start) | f (high_reg vs low_reg -0.76 to -0.96 on E2 / E3) | w |
| E1 / E2 A7 never-active units at the end | f (0.56-0.69) | w / p (0.16-0.45) |
| E3 B decile_error_spearman close / low | f on 2 of 3 seeds each | p |
| E3 B gap_ci95_lower close / low | f on 2 of 3 seeds each | close f on 2 seeds, low p |
| E1 B checks (conf vs planted noise, deciles, gap) | p | f on seed 2 only |
| E1 / E3 C t_sharp | f | f |
| E2 C std_scale_vs_label_sd low | f (0.74-0.77) | f (0.72-0.79) |

## What the model learned
On E1 the modular model's confidence ranks the planted noise (Spearman 0.97, all seeds) and its sd ranks the error
deciles (-1.0). Its uncertainty side reads the known answer as well as the reference, and more stably (the reference
fails on seed 2). The close mean on E1 is not read by either: signal recovery 0.02 of the oracle, a non-blocking
check, as on E5 round 1 without the rank term.

## Where it is right and where it fails
- Gate A (training mechanics) fails only for the modular model, on every env.
- Gate C fails for both: high / low sharpness, and the E2 std scale. It is not modular-specific.
- On the real slice E3, the modular model's sd ranks the close and low errors on 1 seed of 3; the reference does on
  all 3.

## The samples it failed on
Gate checks are aggregates; the row-level reading belongs to the walk-forward arms (`modular-rolling-r*-001`).

## Bias
Not measured by the gates.

## Selective use
Not applicable to gates.

## Why it failed
Three mechanics, each specific to the modular model's heads (the trunk is the same GRU kind):
1. A5: each classification head is a separate tower plus a small head, and its BCE loss is small next to the NIG
   terms. Its share of the trunk gradient is 0.6-2 %. The reference's class heads share the trunk read and pass.
2. A6: high and low push the trunk in opposite directions (cosine -0.76 to -0.96). Both read the same `h` through
   the mean tower; the reference's warn level says its conflict is milder.
3. A7: more than half of the tower units never activate by the end (1-layer MLP towers, width 32, ReLU / GELU).

The E3-B failures (the sd ranks the error on the real slice on only 1 of 3 seeds) follow the design choice that the
uncertainty tower sends no gradient into the trunk (trunk_grad 0). The trunk then holds no features made for the sd.

## Next hypotheses
- H1: preset `coupled` (every tower sends its gradient into the trunk) passes E3-B on 3 of 3 seeds.
  - Refuted if it fails E3-B on >= 2 seeds.
  - Cheapest test: one gates job, about 15 minutes.
- H2: A5 passes when the classification towers read through one shared class tower, or with a class-loss weight.
  - Refuted if the class share stays < 0.02.
  - Test: the gates with that switch.
- H3: A7 passes with GELU towers of width 64, or with no tower dropout.
  - Refuted if more than half the units stay dead.
- The walk-forward arms keep running as a look (C5). The gates do not block them, because the reference fails the
  gates too. A modular default is not proposed before gate A passes.
