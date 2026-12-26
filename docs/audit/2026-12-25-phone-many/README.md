# The phone app's MANY is replaced by the one that chooses its side (owner, 2026-12-25)

- Source: `lab/arch/frozen_many_abs` of branch `claude/admiring-carson-rrcv34` (Round LOSS080, part C, arm `manyabs`), fold 2026Q2, seeds 20 and 21.
  Read only; that branch is not changed. The old MANY stays in git history.
- Rule in the app, both sides: `2 x share` % of the coins in equal amounts, the share of coins it calls up (forecast above the seed's centre) bought from the top of its
  ranking, the rest sold from the bottom, the riskiest fifth of the sells dropped. One side alone: the ranking only, as before.
- `readers/pack_abs.py` writes the app's weights and the PyTorch proof answers; `readers/scores_abs.py` the forecasts of 2023Q1..2026Q2 for
  `docs/audit/2026-12-24-pick/readers/records.py`, whose table is `records.txt` (MASTER, PANEL and IR come out as before).
- Checked: from raw candles the app gives the PyTorch ranking and the same share called up on 2026-04-03, 05-15 and 06-28 (`tests/test_many_as_research.py`).

**Not for money.** Round LOSS080 failed this arm by its own rule (worst run of lost days -114 against -52 and -34 for half and half), on 2021-07..2022-06, unseen, it knew
nothing of the market and lost 0.34 % a trade, and most of its edge over half and half comes from its best 5 % of days. The numbers in `records.txt` are of years the design
was made after seeing, so they are not an estimate of what it will earn.

## The MASTER that chooses its side, beside MASTER (owner, 2026-12-26)

- Source: arm `masterabs` of the same round, epoch 24, fold 2026Q2, seeds 2 and 3, from the run's archives on Drive (`loss080-001/masterabs_sSEED.tgz`);
  no frozen copy of it is in git. `readers/pack_master_side.py` writes `model/master_side.npz` (half precision, as the research scored it) and the PyTorch proof.
- In the app it is its own model, `masterside`, with MANY's rule for both sides. It is not part of "all models". The first MASTER is unchanged.
- History (`records.py`, 8th argument: the run folders, whose saved `test` and `val` scores are used): `records.txt`; every other model's rows come out as before.
- Checked: `./xs check` 7.2e-07; the training run's own 2026Q2 scores come back within 0.004; from raw candles the app gives the PyTorch ranking (order >= 0.99998) and the
  same share called up on 2026-04-03, 05-15 and 06-28 (`tests/test_many_as_research.py ROOT masterside ...`).

**Not for money.** The arm confirms that it forecasts the market on 2022-07..2026-06 (rank correlation +0.112 [+0.026, +0.198]) and earns +0.82 % a trade against +0.31 for half
and half, but fails its rule: worst run -146 against -36. On 2021-07..2022-06, unseen, it does not hold (+0.000; worst run -304 against -55), and without its best 5 % of
days it earns less than half and half.
