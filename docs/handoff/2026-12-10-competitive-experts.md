# Handoff 2026-12-10: competitive experts (owner request 2026-12-09, branch `ccr-527b328f-uhycey`)

Status: open

Asked: experts trained by competition (winner = lowest loss trains; router trained to name the winner; a handicap on the
over-winning expert); then H11 (winner by |y - mu|); then the real 4 h data with four experts and no balancing at lr 5e-5;
then (2026-12-10) the same model at the earlier model size, continued to 30 epochs.

Done and pushed: code (`model/modular/competition.py`, presets `comp2`, `comp2_nobal`, `comp2_abs`, `comp4`, `comp4_nobal`,
trainer hook), tests, pre-registrations and results notes `docs/results/competitive-experts-001.md`, `-002.md`.
Result so far: refuted on E5 (winner-regime MI 0) and on real fold 0 at 8 epochs (close rank IC -0.019 against A0 0.051).

Finished 2026-12-10 (read in `docs/results/competitive-experts-003.md`); the two processes were (Colab T4, runtime id changes), `ce1_big_a0_e30` and `ce1_big_c4nb_e30`
(`docs/audit/2026-12-09-competitive-experts/real/big_*_e30.json`, entry `jobs.rolling`, fold 0, seeds 0 / 1, 30 epochs,
lr 5e-5, d_model 128). Outputs: `MyDrive/crypto/nig_timenet_runs/ce1-big_*_e30/out` (`rolling_summary.md`, per-seed
folders); logs `/content/ce1_*_e30.log`; checkpoints under the config's `run_dir` (resumable: rerun the same command).
Read with `docs/audit/2026-12-09-competitive-experts/real/` style numbers (close rank IC, up share, router load,
coverage), then write `docs/results/competitive-experts-003.md` with the seven C7 headings.
Next: H10 (soft competition first), H12 (winners given), H13 (`fixed3` + market on real); `close_step --check` and the
tests of the touched files still to run once more after the last commit (an interrupted run left that check open).

## Running now (2026-12-10, round 5: GRU trunk, fold 0 only)
Owner: fold 0 only; earlier model was a transformer, so GRU now. Round 4c (7 folds) was stopped by pid, nothing read from it.
Two jobs on the Colab T4 from the worktree `/content/sha-c7a9834`: `gru_a0_e30` and `gru_c4nb_e30` (configs
`/content/ce1_<name>.json` = `docs/audit/2026-12-09-competitive-experts/real/gru_*_e30.json`, logs `/content/ce1_<name>.log`,
outputs `MyDrive/crypto/nig_timenet_runs/ce1-<name>/out`). A job exits cleanly at `--max-minutes 175`: rerun the same command
(`NIG_REPO_DIR` and `PYTHONPATH` at the worktree) to resume. Then read fold 0 (both seeds) against the Round 5 questions in
`PREREGISTERED.md` and write `docs/results/competitive-experts-004.md` (seven C7 headings).
