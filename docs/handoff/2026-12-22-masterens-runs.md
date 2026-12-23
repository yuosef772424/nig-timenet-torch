# Handoff: Round MASTERENS, paused by the owner on 2026-12-23

Status: closed (64 of 64 quarters trained and read, `docs/results/masterens-001.md`; the exam waits for the owner)

Rules: `docs/audit/2026-12-22-masterens/PREREGISTERED.md`; SHUFFLE: amendment 4 of `docs/audit/2026-12-22-xs1/PREREGISTERED.md`.
Every finished quarter is one file on Drive (`crypto/nig_timenet_runs/`), and every command below skips the quarters that exist. **If a runtime closes, only the
quarter it was training is lost.** Do not read the P&L of MASTERENS before all four seeds have both spans.

## State when paused (2026-12-23, owner: finish the quarter in training, then release the L4, go on the next day)
SHUFFLE of XS1 is complete and passes (`docs/handoff/2026-12-22-xs1-gpu-runs.md`). MASTERENS, quarters saved of 8 (scores `.npy` and weights `.pt`):

| seed | `masterens-001/early` | `masterens-001/judged` | left |
|---|---|---|---|
| 2 | 8 | 8 | nothing |
| 3 | 8 | 7 | 2026Q2 |
| 4 | 8 | 5 | 2025Q4, 2026Q1, 2026Q2 |
| 5 | 0 | 0 | all 16 |

20 quarters are left. No P&L of any of these seeds has been read. The L4 also held the weights of the failed Round DIRECT (`/content/direct_runs`); they go
with the runtime, their results are on Drive (`direct-001`).

To resume on a new runtime (GPU, Drive mounted): `python -m nig_timenet_torch.colab_ops setup claude/blissful-hawking-h5k0h6 --dest /content/nig_ens --no-artifact`,
load `/content/nig_env.sh`, `python lab/xs/xs_fetch.py /content/xs` (about 8 minutes), then with R = the `nig_timenet_runs` folder:

    for s in 3 4 5; do
      python -u lab/xs/xs_master.py /content/xs $R/masterens-001/early --early --seed $s
      python -u lab/xs/xs_master.py /content/xs $R/masterens-001/judged --seed $s
    done

Two chains may run side by side on an L4 (`3 4` and `5`). When all 64 files exist, read once: `python -W ignore lab/xs/xs_ens.py /content/xs $R/masterens-001`
(it refuses to read an incomplete round). Then act by the registered rules; the exam opens only if the owner agrees.

The hardening campaign of 2026-12-23 runs in another chat. Finish this round from commit `8a18843` or a later one on this branch, not from the campaign's branch.
