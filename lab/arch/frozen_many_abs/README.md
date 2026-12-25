# frozen_many_abs: the MANY that chooses its side (Round LOSS080, part C)

`weights.npz`: 16 walk-forward quarters (2022Q3 .. 2026Q2), seeds 20 and 21, epoch 24, half precision. Keys: `QUARTER/SEED/weight`, `QUARTER/SEED/centre` (the mean forecast of the 180 validation days before the quarter),
`QUARTER/med` and `QUARTER/mad` (input scaling), `names` (the 158 inputs), `arm`. Built and checked by `docs/audit/2026-12-25-loss080/readers/freeze_abs.py`: every tenth day's scores come back within 0.0004.
The net is `arch_nets.Many(days=1)`; a forecast above the centre calls the coin up; its unit is a five-day move of 10 %.

**Not for money.** On the read days 2022-07 .. 2026-06 its forecast of the market holds (rank correlation +0.17) and a trade earns +1.13 %, but it failed its registered rule (worst run -114) and on 2021-07 .. 2022-06, which it had not
seen, it knew nothing of the market (-0.001) and lost 0.34 % a trade. For a paper book only.
Backup: Drive `crypto/nig_timenet_runs/loss080-001`.
