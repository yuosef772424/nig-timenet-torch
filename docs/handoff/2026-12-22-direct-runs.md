# Handoff: Rounds DIRECT and DIRECTW, runs in progress

Status: closed (both rounds read: docs/results/direct-001.md and docs/results/directw-001.md)

Rules: `docs/audit/2026-12-22-direct/PREREGISTERED.md` and `PREREGISTERED_WIDE.md`. Outputs on Drive under `crypto/nig_timenet_runs/`.

| run | machine | command (in the checkout, `/content/nig_env.sh` loaded) | output |
|---|---|---|---|
| DIRECT part 3, 23 coins, depth x seed x 7 folds | L4 runtime, CPU cores | `bash lab/direct/depth_grid.sh CONFIG ARTIFACT OUT 7` (CONFIG: the job JSON of `modular-rolling-y365wd-001`) | `direct-001` |
| DIRECTW, wide daily, depth x seed x 8 quarters | T4 runtime | `python lab/xs/xs_fetch.py /content/xs`, then `bash lab/direct/wide_round.sh /content/xs OUT` | `directw-001` |

Both resume: run the same command again. Read each once, when complete: the depth by validation only, then the accept rule.
