# RESTORE: what left the tree, and how to get it back

Closed material is deleted, not moved: git keeps it. The restore point of the 2026-12 clean-up is commit `818363f`, the end of phase 1 (PR #86). GitHub keeps
it under `refs/pull/86/head` even if the branch is deleted.

```bash
git fetch origin refs/pull/86/head                       # once per clone
git show 818363f:docs/audit/2026-11-22-n8-account/scan.py  # read one file
git checkout 818363f -- docs/audit/2026-11-22-n8-account   # bring a folder back
git ls-tree -r --name-only 818363f -- docs/audit           # what was there
```

A results note or an old decision may name a path below: read it from the restore point.

## Removed 2026-12-23 (HC12)
| path | what it was | what stays |
|---|---|---|
| `docs/audit/2026-12-12-lab-runs-battery/{reports,maker,hold5}/` | 585 files, 36 MB: report text, tables and charts of 13 lab runs | the README, the three SUMMARY tables, the Colab script |
