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
