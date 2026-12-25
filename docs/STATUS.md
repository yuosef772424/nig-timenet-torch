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
| N11-plan | Plan: modular model (towers with own losses, routed experts, Bayesian layer) | in progress |  | branch `claude/multi-expert-model-improvement-h9lfiy` |
| MT | Modular trainer: one loss per branch, branch audit, decision head, path labels | in progress | #83 merged 2026-12-08; work continues on the same branch | branch `claude/multi-expert-model-improvement-h9lfiy`; plan `docs/plans/2026-12-06-modular-trainer.md`; 2026-12-12: Round LIVE FAIL on fold 7 (`docs/results/live-001.md`), Round BB FAIL (`bb-001.md`), TRIO (`trio-001.md`), SEAL FAIL (`seal-001.md`: -0.35 %/day on 2026-10-01..12-11), PBO WEAK (`pbo-001.md`), FACTATTR OWN EDGE + BREAK in Aug 2026 (`factattr-001.md`), AGEDECAY FLAT (`agedecay-001.md`), BREAKDESC none separates (`breakdesc-001.md`), ALPHAATTR DIFFUSE: long top-momentum alt rallies (`alphaattr-001.md`); lab/ sandbox; SLOT1K training; trading bot `src/nig_timenet_torch/trade/` (paper only, `docs/trading/RUNBOOK.md`); next: SLOT1K read, PAPERFWD, ALPHAATTR |
| XS1 | Wide daily cross-section: published models (MASTER, Kronos), Rounds MASTERENS and DIRECT158, the paper book | in progress | `docs/results/masterens-exam-001.md` | branch `claude/blissful-hawking-h5k0h6`; the exam ended UNDECIDED (+0.010 on the sealed coins, now spent); HOLDCOIN: it earns the same on coins it was not trained on (`docs/results/holdcoin-001.md`); OWNMSE: our model with MASTER's loss passes the nine rules (`docs/results/ownmse-001.md`); NOCOINS: MASTER without attention between coins earns about the same (`docs/results/nocoins-001.md`); the frozen model runs on paper from 2026-12-24 (`docs/audit/2026-12-23-master-paper/PREREGISTERED.md`, weekly `python lab/xs/xs_paper.py ROOT`); never change `lab/xs/frozen_masterens` or a recorded row |
| WF1 | WHENFAILS: when the trained models fail; SHORTRISK and PICK, the second and third paper books (owner 2026-12-24) | in progress | `docs/results/whenfails-001.md`, `docs/results/pick-001.md`, `docs/results/baddays-001.md`, `docs/audit/2026-12-24-shortrisk-paper/PREREGISTERED.md`, `docs/audit/2026-12-24-pick-paper/PREREGISTERED.md` | branch `claude/nifty-feynman-os699i`, built on `claude/blissful-hawking-h5k0h6`; both books run from 2026-12-25, `python lab/xs/xs_short.py ROOT`; never change `lab/xs/frozen_shortrisk` or a recorded row; `apps/xs-trader`: the owner's phone desk (Termux, NumPy only, paper by default) |
| HC12 | Hardening campaign 2026-12: wrong designs and costly parts | todo | brief `docs/hardening/BRIEF-2026-12-23.md` | starts in its own chat, from branch `claude/blissful-hawking-h5k0h6` |
| CE1 | Competitive experts: winner-take-all look on E5 (refuted on E5 and on the real 4 h fold 0, `docs/results/competitive-experts-001.md`, `-002.md`) | in progress |  | branch `ccr-527b328f-uhycey` |
| LB1 | Battery + check reports for the lab's DeepSeek token-LM runs (owner task 2026-12-12) | in progress |  | branch `claude/trusting-wozniak-mcxni3` |
| DP0 | Data pipeline v2 (bar store, columns, index, normalisers, channel, trainer path) | in progress | handoff `docs/handoff/2026-12-05-data-pipeline-v2.md` | branch `claude/data-processing-upgrade-plan-21ybf7` |
| H7 | Register and review tooling (fourth R-REVIEW) | todo | | counter derived, CSV columns, check-job vs colab-results, rmtree ratchet; fifth review adds 12 suggestions (RunIdentity with split settings, PR-section CI check, merged-row archive) |
| TR1 | Trainer switches (clip, wd groups, EMA, init, timing, train gap) | todo | | B-018, B-007, HF-37 |
| G3r | Gates on the baseline configuration | todo | | 3 seeds |
| M1 / M2r | Memorization study: CPU part / short GPU arms | todo | | B-038; protocol section 5; r2 shows overfit after epoch 1 |
| TR2 / T5r-s1 | Input pipeline + step time / baseline seed 1 | todo | | B-008; job `baseline-001-s1` |
| T6 | Switches: T6a (1-3), T6b (4-6), T6c (architecture, evidence-driven) | todo | | |
| T7r | Gates, then baseline vs all switches (`all-001`) | todo | | needs T5r, T6 |
| T8 | Ablate or diagnose, fix, propose default | todo | | needs T7r |
| D1 / D2; F1, F3-F5 | Model doctor (checks / attribution + run); reproducibility + version, model card, final evaluation (owner asks), release | todo | | doctor: protocol section 6; F4 only on the owner's request (C5) |

Owner decision 2026-11-07: the goal is **T-profit** (profit after costs, default 0.0008 per side, from any use of the outputs; T-skill / T-conf / T-sharp are means). **O-1 CLOSED**: close-head T-sharp is informational only. Direction suspended for high/low. O-2 to O-5 and O-7 were about the plan of November and are moot (`docs/roadmap_archive.md`). Open: **O-6** the holdout of the final evaluation (today: the 183 sealed coins and the days from 2026-07-01 on, both closed). **O-8 CLOSED** 2026-12-06: the MX arms use the 4 h horizon; **O-9 CLOSED** 2026-12-06: the trunk's own objective is sample difficulty (`docs/plans/2026-12-06-modular-model.md` section 6).
