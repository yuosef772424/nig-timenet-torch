# Raw numbers of round 3 (real 4 h, fold 0), read from Drive `nig_timenet_runs/ce1-real-{a0,c4nb}/out` on 2026-12-09

| arm | seed | close rank IC TEST | best / epochs | share up (realised 0.507) | std of mu | close 80 % cov. (see summary: 0.9 level) | close model book net / day-trade (always up -0.133 %) | router load at eval |
|---|---|---|---|---|---|---|---|---|
| A0 | 0 | 0.0502 | 8 / 8 | 0.505 | 0.146 | 0.92 | -0.140 % | - |
| A0 | 1 | 0.0510 | 8 / 8 | 0.741 | 0.129 | 0.92 | -0.137 % | - |
| C4NB | 0 | -0.0384 | 8 / 8 | 0.672 | 0.845 | 0.53 | -0.144 % | 0.690 / 0.305 / 0.006 / 0.000 |
| C4NB | 1 | +0.0005 | 8 / 8 | 0.316 | 0.788 | 0.53 | -0.178 % | 0.015 / 0.681 / 0.301 / 0.003 |

Fold means (rolling_summary.md): close rank IC A0 0.0506 (sd over seeds 0.0005), C4NB -0.0190 (0.0275); high rank IC
0.361 / 0.341; low rank IC 0.442 / 0.408; close coverage of the interval 0.919 / 0.526; close share_std_below_move
0.000 / 0.330. Context: R4 (same recipe, lr 3e-4) 0.0677 / 0.0690 (`docs/results/mx-real-4h-001.md`).
