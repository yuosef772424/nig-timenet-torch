# STATUS
> Reading order: `CLAUDE.md`. Each step's own tests green before the next step starts. Update your row in the same PR (`python -m tools.close_step`);
> obstacles go under `## Friction` of the PR description. Keep this file under 60 lines.
Closed rows, the port record, the finished hardening campaign 2026-11, the done list and the GPU results are in `docs/status_archive.md` (append-only). All docs: `docs/INDEX.md` (generated). States: `todo` / `in progress` / `PR open` / `merged` / `closed (rejected)` / `skipped (reason)`.

## Hardening 2026-11b (`docs/hardening/PLAN-2026-11b.md`; audit `docs/hardening/audit-2026-11b/`, 177 findings)
Launched 2026-11-21 (owner: structure and clarity). HB1 done in MG4 #74 (D-041). HB2-HB8 merged in PR #75 (2026-11-22, 2d0404c; D-042..D-048; HB3-HB8 by Sonnet agents in worktrees, checked by the lead): rows in `docs/status_archive.md`, the plan's Outcome. Left for later / owner decisions: B-14 (market-neutral numbers), A-09, A-18 (which label-scale component stays), D-16 / D-33 / D-35 (manifests), C-16 (job defaults), C-35, the E3 budget.

## Roadmap (`docs/ROADMAP.md`, rules `docs/RULES.md`, protocol `docs/MODEL_DEV_PROTOCOL.md`)
PRs since the last R-REVIEW (the sixth, 2026-12-08, `docs/reviews.md`): `python -m tools.review_counter` counts them from the merge history.

| Step | Title | State | PR / job | Note |
|---|---|---|---|---|
| XS1 | Wide daily cross-section: published models (MASTER, Kronos), Rounds MASTERENS and DIRECT158, the paper book | in progress | `docs/results/masterens-exam-001.md` | branch `claude/blissful-hawking-h5k0h6`; the exam ended UNDECIDED (+0.010 on the sealed coins, now spent); HOLDCOIN: it earns the same on coins it was not trained on (`docs/results/holdcoin-001.md`); OWNMSE: our model with MASTER's loss passes the nine rules (`docs/results/ownmse-001.md`); the frozen model runs on paper from 2026-12-24 (`docs/audit/2026-12-23-master-paper/PREREGISTERED.md`, weekly `python lab/xs/xs_paper.py ROOT`); never change `lab/xs/frozen_masterens` or a recorded row |
| WF1 | WHENFAILS: when the trained models fail and whether it could be known (owner task 2026-12-24) | in progress | `docs/results/whenfails-001.md` | branch `claude/nifty-feynman-os699i`, built on `claude/blissful-hawking-h5k0h6`; read only, nothing trained; next: the owner's yes to SHORTRISK as a paper book |
| DP0 | Data pipeline v2 (bar store, columns, index, normalisers, channel, trainer path) | in progress | handoff `docs/handoff/2026-12-05-data-pipeline-v2.md` | code merged in #84; open: evaluation without an artifact, label semantics, the default switch (steps 1, 2, 6 there); branch `claude/data-processing-upgrade-plan-21ybf7` |

Owner decision 2026-11-07: the goal is **T-profit** (profit after costs, default 0.0008 per side, from any use of the outputs; T-skill / T-conf / T-sharp are means). **O-1 CLOSED**: close-head T-sharp is informational only. Direction suspended for high/low. O-2 to O-5 and O-7 were about the plan of November and are moot (`docs/roadmap_archive.md`). Open: **O-6** the holdout of the final evaluation (today: the 183 sealed coins and the days from 2026-07-01 on, both closed). **O-8 CLOSED** 2026-12-06: the MX arms use the 4 h horizon; **O-9 CLOSED** 2026-12-06: the trunk's own objective is sample difficulty (`docs/plans/2026-12-06-modular-model.md` section 6).
