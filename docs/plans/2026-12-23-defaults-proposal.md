# Proposal: defaults to change (HC12, 2026-12-23), answered the same day

Status: ANSWERED by the owner on 2026-12-23: yes to the lead's view on every row. No default value moves, so there is no record in `docs/decisions/` (that folder holds
changed defaults only); this page is the record.

## The answer, in force
Nothing in the code: no default value moves, and a job file written before today runs as before. What changes is where a new round starts:

- **Row 1:** `docs/jobs/template-rolling-direct.json` is the file to copy. Its model preset is `direct`. The preset `branched` stays for reruns and is marked old.
- **Row 2:** its label option is `relative: "scaled"`. `relative: true` keeps its meaning, because changing it would silently change every old job.
- **Row 4:** the close mean is trained, selected (`val_rank_ic_close_path`) and traded; there is no decision head.

A run that still uses one of the old designs says so (`src/nig_timenet_torch/workflow/design_warnings.py`). An arm may do that on purpose; its pre-registration says why.

### Not decided
- **Row 3**, the decision head paid on the scaled move: idea PAYSCALED in `docs/plans/IDEAS.md`.
- **Row 5**, the default model size: idea SIZE there, after MASTERENS is read.
- The deployed Y365 configuration is not touched. It changes only through its own round and record.

## The proposal, as the owner read it
First, what to expect: the repairs find planted signals, but the repaired model still loses after costs on real data (`docs/results/direct-001.md`,
`docs/results/directw-001.md`). The reason to change a default is that a new round should not start from a known fault, not a profit.

| # | today | proposed | evidence | risk of changing | lead's view |
|---|---|---|---|---|---|
| 1 | preset `branched`: no direction loss reaches the stem or the trunk | point new branched jobs at preset `direct`; keep `branched` for reruns, marked old | blind audit 6: recovery 0.05 against 0.41 for a ridge | none for old runs: a preset is chosen by name | yes |
| 2 | `relative: true` takes the mean off, then divides by risk | the same word stays; new jobs use `relative: "scaled"` | blind audit 2: 19 % of the label's variance is market, 2 % after | changing what `true` means would silently change every old job: do not do that | yes, in the job templates only |
| 3 | the decision head is paid on the raw move | `payoff: {relative: "scaled", risk_scaled: true}` for cross-section jobs | blind audit 1; but there the planted P&L fell from 48 to 41 bp with `relative: true` | a head that is worse on its own payoff | not alone: one arm first |
| 4 | the epoch is picked on `val_rank_ic_min_reg` while another head trades | trade the close mean and select on `val_rank_ic_close_path` | blind audit 3 | goes with row 1: `direct` has no decision head | yes, with row 1 |
| 5 | the default model size | no change now | B-082 (a model 4 x smaller is 2.6 x faster and not worse); `direct-001`: depth 2 is enough | the deployed model would need a new round | decide after MASTERENS is read |

The deployed Y365 configuration (`docs/jobs/modular-rolling-y365wd-001.json`) uses all four faulty designs of rows 1 to 4. It is not touched by any row
above: it changes only through its own round and record.

What could leave the code after a yes: the competitive and winner-takes-all experts. Fourteen rounds, and no expert arm passed its rule or clearly beat the
model without experts (`docs/results/competitive-experts-001.md` to `-014.md`). Nothing was removed here, because the arm WTA is trained and not read yet
(`docs/plans/IDEAS.md`), and tests, jobs and presets name them. The decision head stays: B-096 (flat on every row) was the first configuration, and the
deployed book trades on it.
