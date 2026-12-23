# RESTORE: what left the tree, and how to get it back

Closed material is deleted, not moved: git keeps it. The restore point of the 2026-12 clean-up is commit `818363f`, the end of phase 1 (PR #86). GitHub keeps
it under `refs/pull/86/head` even if the branch is deleted.

```bash
git fetch origin refs/pull/86/head                       # once per clone
git show 818363f:docs/audit/2026-11-22-n8-account/scan.py  # read one file
git checkout 818363f -- docs/audit/2026-11-22-n8-account   # bring a folder back
git ls-tree -r --name-only 818363f -- docs/audit           # what was there
```

A results note or an old decision may name a path below: read it from the restore point. A live doc writes such a path as `818363f:docs/...`, the form
`git show` takes.

## Removed 2026-12-23 (HC12)
| path | what it was | what stays |
|---|---|---|
| `docs/audit/2026-12-12-lab-runs-battery/{reports,maker,hold5}/` | 585 files, 36 MB: report text, tables and charts of 13 lab runs | the README, the three SUMMARY tables, the Colab script |
| `docs/audit/2026-11-17-*` to `2026-11-22-*`, every file but the `.md` ones (15 folders) | 103 scripts, printed outputs and charts of closed November rounds, 2.6 MB | every pre-registration, report and note; the results notes in `docs/results/`; `2026-11-14-model-first`, `2026-11-16-panel`, `2026-11-18-snapshot-panel` and `2026-11-21-independent-review` whole (code or tests cite them) |
| `experiments/masked_dual/` | a stand-alone trial with its own runner and four result files; nothing imports or cites it | - |
| `docs/handoff/`: the 14 of November, and `2026-12-06`, `-10`, `-12`, `-17`, `-18`, `2026-12-22-direct-runs` | handoffs whose rounds are read and written up | `docs/results/`, `docs/plans/IDEAS.md`; what they left open: `docs/handoff/2026-12-23-open-points.md` |
| rows of `docs/suggestions.csv` (283 of 309), `docs/bottlenecks.csv` (57 of 98) and `docs/friction_log.csv` (202 of 211) | declined, done, stale or parked rows; friction read by the six reviews | the open rows; each bottleneck and each suggestion that had no verdict yet has its reason in `docs/registers_closed.csv` |
| `eval/chicks_plots.plot_confusion_matrix_heatmap`, `data/fetch.fetch_symbol`, `core/timeframe.smallest_tf`, `data/store/column_kernels.roll_sum` (in `src/nig_timenet_torch/`) | four functions nothing called, tested or documented | `fetch_all` downloads the candles; `roll(x, w, f)` takes any reduction |
| the plan of November in `docs/ROADMAP.md` (N1 to N11, H7 to D2, F2) | moved, not deleted | `docs/roadmap_archive.md` |
