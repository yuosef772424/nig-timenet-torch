# Handoff 2026-12-17: direction lean at the start of training and the collapse of the mean (owner task)

Status: open

- **Asked (owner, 2026-12-17):** fix the model's direction bias at the start of training and its collapse toward the
  mean, without a term that penalises the lean and without forcing a distribution on the outputs.
- **Code (off by default, branch `claude/keen-galileo-pw1tkd`):** `heads.mean_init` ("zero": the mean head's last
  layer starts at 0), `heads.mean_scale` ("own_sd": the mean head's output times the row's own detached predictive
  sd). Tests `tests/model/modular/test_mean_init.py`.
- **Probe:** `docs/audit/2026-12-17-balance-collapse/probe.py`, pre-registration `PREREGISTERED.md` there. CPU runs on
  E5 / E4 (3 seeds, minutes each) are summarised in `docs/results/balance-collapse-001.md`.
- **Ran on Colab (T4, commit bf2477c; finished, read in the results note, raw lines in `docs/audit/2026-12-17-balance-collapse/real/`):** the real 4 h artifact (`/content/art1`, top 100 coins, 100 000 rows, GRU
  d_model 128, lr 3e-4, 8 epochs), arms GA0 / GR / GS / GRS x seeds 0, 1; two processes
  (`bc-p1`: GA0, GRS; `bc-p2`: GR, GS). Outputs: `MyDrive/crypto/nig_timenet_runs/balance-collapse-001/{p1,p2}/
  results.jsonl` (one line per arm x seed, a trace per epoch). Poll: `colab_ops out <pid>`. If the runtime dies: rerun
  the two commands (each run starts from scratch; a finished line in results.jsonl is kept).
- **Next (owner's choice):** a walk-forward arm (rule C4 / C7) with
  `split.target_mode relative` + `heads.mean_scale own_sd` against the baseline.
