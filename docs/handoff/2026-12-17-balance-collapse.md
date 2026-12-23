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

## Part 2 (owner 2026-12-17: apply the suggestions and the next step on a smaller model, more seeds)
- Done: log-only `val_mean_up_<t>` / `val_label_up_<t>` / `val_mean_slope_<t>` every epoch (`trainer/mean_shape.py`,
  `stats.metrics.calibration_slope`); ROADMAP N2 superseded; mx7-e5 H3 answered; small-vs-big single split read
  (`real/results_small_*.jsonl`: same IC, less over-dispersion, not faster on the T4 runtime's 2 CPU cores).
- **Running on Colab (T4, checkout `/content/nig_bc` at 54d1425, env `/content/nig_bc_env.sh`, started 15:07 UTC):**
  `bc-wf-{sa0,sr,srs}-001` (7 folds x seeds 0-4, workers 1, the three arms side by side), outputs
  `MyDrive/crypto/nig_timenet_runs/bc-wf-<arm>-001/out/fold_<f>_seed_<s>/`. Resume after a dead runtime: rerun the
  same three commands (the rolling job resumes finished fold-seeds). Read: `read_wf.py /content/art1 OUT.json
  sa0=<out> sr=<out> srs=<out>` (copy of the script at `/content/read_wf.py`); then the results note
  `balance-collapse-002.md`.
- **Update 15:35 UTC:** `-001` stopped (under-trained: every fold-seed best at epoch 10 of 10; Amendment 1). Now
  running `bc-wf-{sa0,sr,srs}-002` (checkout `/content/nig_bc` at a3b7798, up to 40 epochs, patience 5), outputs
  `MyDrive/crypto/nig_timenet_runs/bc-wf-<arm>-002/out/`. The job stops at 180 minutes; rerun the same command to
  resume the remaining fold-seeds. Read with `read_wf.py` as above (`=<...-002/out>`).
- **Update 15:55 UTC:** 002 stopped (CPU-bound, Amendment 3). Running `bc-wf-{sa0,sr,srs,srm}-003` (checkout
  `/content/nig_bc` at 6eb5790): seeds stacked per fold, small transformer trunk, Kendall off, up to 40 epochs;
  outputs `MyDrive/crypto/nig_timenet_runs/bc-wf-<arm>-003/out/`. Requeue a job that stops at 180 minutes with the same
  command; read with `read_wf.py ... sa0=<..-003/out> sr=... srs=... srm=...`.
- **Update 16:35 UTC:** the T4 runtime went offline (the owner moved to an L4: 12 cores, 53 GB). 003 resumed on the L4
  (checkout `/content/nig-timenet-torch` pinned at 6eb5790, the run's commit; configs `/content/cfg/bc-wf-<arm>-003.json`
  with `workers 3`: each arm's folds split over 3 processes, the 5 seeds stacked in each, 12 processes). Fold 0 of
  every arm was finished on the T4; fold 1 resumes from its Drive checkpoints. Requeue at 180 minutes with the same
  command (`colab_ops start ". /content/nig_env.sh && cd /content/nig-timenet-torch && NIG_REPO_DIR=... python -u -m
  nig_timenet_torch.jobs.rolling --config /content/cfg/bc-wf-<arm>-003.json --out <R>/bc-wf-<arm>-003/out
  --max-minutes 180"`).
- **Update 17:35 UTC:** 003 finished and read (`docs/results/balance-collapse-002.md`). Running on the L4: the DIR round
  `dir-{d1,dfp,dpd}-001` (checkout at 5484190, artifact `/content/art1_p5` = art1 + path labels, configs
  `/content/cfg/dir-*-001.json`, workers 3, seeds 0-2 stacked, folds 0-2), outputs `<R>/dir-<arm>-001/out`. Read with
  `docs/audit/2026-12-17-direction/read_dir.py /content/art1_p5 OUT.json d1=<out> dfp=<out> dpd=<out>`.
- **Update 18:40 UTC:** a NEW L4 runtime (the earlier one went offline at ~18:00; dir-dfprj-001 was cut, its Drive
  outputs to be checked; dir-ds1 / ds1r not started). Running: flip-the-chart on the real artifact
  (`docs/audit/2026-12-17-flip/flip_real.py`, pre-registered), arms A / R x seeds 0-2 as six processes, outputs
  `MyDrive/crypto/nig_timenet_runs/flip-real-001/<arm>-s<seed>/results.jsonl`. Next: ds1 / ds1r (build
  `/content/art1_p5x` first: `python -m nig_timenet_torch.data.path_labels /content/art1 /content/art1_p5x --bars 5
  --extremes`), then dfprj.
- **Update 19:00 UTC:** flip-001 read (`docs/results/flip-001.md`). Running on the L4 (runtime b74c35b6…, checkout at
  87e3731): `dir-ds1-001`, `dir-ds1r-001` (deep side, artifact `/content/art1_p5x`), and the flip round 2 check
  (`flip_check.py`, arms A / R x seeds 3-5, outputs `<R>/flip-check-002/<arm>-s<seed>/results.jsonl`).

## State at 19:45 UTC (for the next session after the owner compacts this chat)

### What was asked (owner, 2026-12-17, in order)
1. Fix the model's direction lean at the start of training and its collapse toward the mean WITHOUT a penalty and
   WITHOUT forcing output distributions. 2. Apply the suggestions; small model, more seeds (later 3 seeds x 3 folds
   first, the rest only if it improves). 3. A direction model on the first of the next 5 bars that passes the cost
   (label, not payoff; the loss grows with the bar; no "do not enter" yet). 4. The deep side ("shooting star or
   hammer"). 5. Invent targets; flip the chart (mirror) and judge it; harder / softer large-move loss for the
   model-and-mirror; is there logic in flipping the directions or orienting every window one way.

### Findings (each with its note; all exploratory, rule C5)
- `docs/results/balance-collapse-001.md`: the start lean is the mean head's random init offset (seed picks the side);
  the trained lean is the absolute label's market level. The E4 collapse is the mean head's unit; on REAL data the mean
  is not collapsed but over-dispersed (calibration slope 0.04-0.26).
- `balance-collapse-002.md` (walk-forward 7 folds x 5 seeds): the median-relative label (sr) halves the lean
  (+0.136 -> +0.075) and keeps the IC (+0.002); the mean centre flips it (the NIG location is robust); own_sd neutral;
  the 5-seed mean adds about +0.005 IC everywhere.
- `dir-001.md`, `dir-002.md`: the absolute first-passage / graded / one-bar direction heads all collapse to "always
  long"; the market-relative first-passage label (dfpr, dfprj) is above the base on 8-9 of 9 fold-seeds by +0.7 ..
  +1.5 points, short of the rule; the deep side trains to the base rate.
- `flip-001.md`, `flip-002.md`: the model-and-mirror mean removes the lean on every seed (E4 and real) but costs a fifth
  of the real IC: the mirror is right, and what it cancels is the volatility effect (a mirror-invariant signal, the
  model's EVEN part, IC about 0.03; the odd part about 0.043). Harder / softer large-move losses: no gain. The mirror's
  tails: refuted on VAL. Flipping the labels (up <-> down) only negates the model; orienting every window one way would
  erase the volatility effect like mirror training (flip-002 H1, H3).

### Running at 19:45 UTC on the L4 (runtime b74c35b6…, checkout /content/nig_v at 2c94845 + a docs-only pull)
`dir-dfprv1-001`, `dir-dfprv2-001` (VOLBARRIER: barrier = 1 / 2 trailing sds; artifact /content/art1_p5t), outputs
`MyDrive/crypto/nig_timenet_runs/dir-dfprv{1,2}-001/out`. Read: `VOL_K=1 python docs/audit/2026-12-17-direction/read_dir.py
/content/art1_p5t OUT.json dfprv1=<out>` (and VOL_K=2 for dfprv2): the `volrel_*` columns judge the rule of
`PREREGISTERED.md` round 4; then add the reading to `dir-002.md` or a `dir-003.md`.

### Code added (all off by default; D-060)
`heads.mean_init`, `heads.mean_scale`, `split.target_center`, log-only `val_mean_up / val_label_up / val_mean_slope`,
`stats.metrics.calibration_slope`, decision terms `first_profit`, `first_passage` (+ relative, vol_k), `deep_side`,
`path_direction allow_flat`, selection `val_decision_loss`, `data.path_labels --extremes --trail`. Readers:
`docs/audit/2026-12-17-balance-collapse/{probe,read_wf}.py`, `docs/audit/2026-12-17-direction/read_dir.py`,
`docs/audit/2026-12-17-flip/{flip_probe,flip_real,flip_check}.py`.

### Open ideas (rows in `docs/plans/IDEAS.md`), the lead's order
1. FLIPDECOMP: an odd head (mirror-trained) + an even head (cross-section-demeaned, no mirror), summed.
2. VOLBARRIER: running (above). 3. RANKTARGET / BCSYM: a symmetric rank or dispersion-scaled relative target.
4. BCSEEDBOOK: a book on the 5-seed mean (no training). 5. DIRFLAT: "do not enter" (owner: later).
6. LOWVOL as a target of its own: the even (volatility) part is a third to a half of the ranking skill.

### Things that cost time (for the PR's Friction section)
- Colab quick tunnels died or rotated ~8 times (502 / 530, no DNS); a new runtime meant a new setup.
- `rolling.workers` with 5 seeds launches one process PER SEED; the stacked trainer refuses Kendall weighting and the
  GRU trunk (vmap over cuDNN); the job's day metrics refuse a relative target; `val_decision_loss` needed a fallback
  when the decision is joined into the trunk. The bridge's exec output is cut near 16 kB (gzip + base64 to fetch).
- Rule G2 counts `"name" in seq` as a mode-name comparison (use a named tuple constant).

### Not done yet in this PR
No PR opened (the owner did not ask). Before one: `python -m tools.close_step --step BC1 --pr N --state "PR open"`,
paste the B1 section, `## Friction` and `## Suggestions` (rule F5), bottlenecks.csv.
