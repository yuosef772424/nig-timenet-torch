# Handoff: SHUFFLE of XS1 and Round MASTERENS, runs in progress

Status: open

Rules: `docs/audit/2026-12-22-masterens/PREREGISTERED.md`; SHUFFLE: amendment 4 of `docs/audit/2026-12-22-xs1/PREREGISTERED.md`.
Every finished quarter is one file on Drive (`crypto/nig_timenet_runs/`), and every command below skips the quarters that exist. **If a runtime closes, only the
quarter it was training is lost.** Do not read the P&L of MASTERENS before all four seeds have both spans.

| job | machine | output |
|---|---|---|
| SHUFFLE, eight quarters in order | L4 | `xs1-001/shuffle/master_s0` |
| SHUFFLE, the last three quarters, to save time | T4 | the same folder; the L4 trains whatever the T4 did not finish |
| MASTERENS seeds 2, 3 | L4 | `masterens-001/early`, `masterens-001/judged` |
| MASTERENS seeds 4, 5, after the L4's SHUFFLE ends | L4 | the same |

To resume on a new runtime (GPU, Drive mounted): `python -m nig_timenet_torch.colab_ops setup claude/blissful-hawking-h5k0h6 --dest /content/nig_ens --no-artifact`,
load `/content/nig_env.sh`, `python lab/xs/xs_fetch.py /content/xs` (about 8 minutes), then with R = the `nig_timenet_runs` folder:

    python -u lab/xs/xs_master.py /content/xs $R/xs1-001/shuffle --shuffle --seed 0
    for s in 2 3 4 5; do
      python -u lab/xs/xs_master.py /content/xs $R/masterens-001/early --early --seed $s
      python -u lab/xs/xs_master.py /content/xs $R/masterens-001/judged --seed $s
    done
