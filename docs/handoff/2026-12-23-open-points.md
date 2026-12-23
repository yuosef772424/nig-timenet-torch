# Handoff 2026-12-23: what the closed handoffs left open

Status: open

The handoffs of November and of 2026-12-06 to 12-18 were closed on 2026-12-23; their text is at the restore point (`docs/RESTORE.md`). This is all that was
still open in them. Paths under `$D` are on Drive: `MyDrive/crypto/nig_timenet_runs`. Ideas are not repeated here: they have rows in `docs/plans/IDEAS.md`.

| from | open point | how to go on |
|---|---|---|
| SLOT1K (12-12) | paused by the owner at 7 of 21 fold-seeds (folds 0-1 all seeds, fold 2 seed 2) | `WORKERS=3 readers/run_slot1k.sh modular-rolling-y365slot1klr-001 slot1klr` on commit `0aa9354`; the readers are in `docs/audit/2026-12-06-mx-real-4h/readers/`; rule: "Round SLOT1K" in its PREREGISTERED.md |
| N11 (12-06) | Round BAT (a printed battery, not judged): y365c, s8b, h10, h20 done; s8 and xes8 / xes8b failed, the cause is not read | `colab_ops setup <branch> --no-artifact`, then `P=2 THREADS=4 bash readers/run_bat.sh <studies>` |
| N11 (12-06) | the router's selection bias also moves in the diagnostic forwards of gate A | remember it when reading a router |
| N11 (12-06) | the gate run refuses `split.cross_section`: `relative` / `market` are gated without their peers | state it in the note of a gated run |
| N11 (12-06) | `split.coin_channel` must stay off for `modular`: the coin id would be read as a numeric feature | a setting rule, nothing to run |
| Owner's TF notebook (12-18) | its high / low is probably decoded from the wrong anchor, and it scores rows that are not real candles | `docs/results/owner-tf-battery-001.md` |
| Modular experiments (11-30) | the recipes page, the changelog and the notebook of `src/nig_timenet_torch/experiment/` were never written | write them when somebody plugs in another trainer or data source; `tests/experiment/test_template.py` is the example until then |
