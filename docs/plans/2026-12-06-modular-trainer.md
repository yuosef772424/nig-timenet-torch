# Plan — A modular trainer: one loss per branch, no timid model, a path-aware direction loss, fast training (owner task 2026-12-06)

Status: owner approved every proposal of section 6 (2026-12-06, "agreed to all your proposals, start building");
building. Built (D-056): MT1 / MT2 core (trainer.objectives, trainer.branch_audit: one loss per branch, the trunk only
by its own objective, exact audit, per-branch clip; `TrainSettings.objectives` / `decision_loss`;
`val_rank_ic_min_reg`), MT4 model part (modular preset `branched`: per-target towers, decision head; ordered means
off by default), MT5 (path labels, `add_path_labels_artifact`), MT6 decision terms `payoff` / `path_direction`
(`crps_t` not built: torch has no Student-t CDF). Verified on CPU through the rolling job entry (test table, battery,
panel report); on the real 4 h panel (round 3, `docs/results/mx-real-4h-002.md`) the audit holds, but the decision head is 100 % flat (flat_cost below the mean side penalty: H13) and high / low collapse with the trunk on difficulty only (H14). Not built: MT0 timidity metrics, MT3 speed-ups, MT7 E6, MT8, per-branch early stop. Steps MT0-MT9 are in section 4; section 3.0 is the owner's isolation rule, which overrides 3.1 where they differ.
It follows the modular model (`docs/plans/2026-12-06-modular-model.md`, N11) and its results:
- `docs/results/mx-gates-001.md`
- `docs/results/mx-real-4h-001.md`

Rule A2: this plan is merged to `main` before the first TR step session starts.

## 1. What the owner asked (2026-12-06, translated)

1. **Build the trainer.** It runs several losses, and each loss has its own branch.
2. **Fix the timid ("cowardly") model.** Training must encourage the model to make real calls. A wrong direction must
   not be punished in a way that teaches it to say nothing.
3. **A direction loss that reads the path after the entry.** Example: the model predicts up and the next candle falls.
   - If the third candle closes above the entry, the penalty is small.
   - If only the fourth does, the penalty is a little larger.
   - If only the fifth does, it is larger again.
4. **Ways to train fast.**

## 2. Facts from the code and the results (what the plan builds on)

- **One trainer only (rule G5).** A test forbids `.backward()` / `.step()` outside `trainer/` and a second `Trainer`
  class. So the new trainer cannot run beside today's. It replaces it in place. Today's behaviour becomes a preset
  (`legacy`), and that preset must reproduce today's runs before the old code goes (MT1).
- **Today's trainer** (`trainer/`, 23 files, about 3600 lines):
  - It sums every loss and does ONE backward (`trainer.py::compute_losses`).
  - Its switches grew one by one: Kendall weighting, D-032 cross-section loss, direction balance, loss balancers,
    staged training, day weights.
  - It knows nothing of branches. The only model hook it calls is `regularization_loss()`.
- **The modular model already offers a trainer-agnostic interface** (`model/modular/assembly.py:170-219`):
  - `extra_losses()`, `param_groups()` (named branches), `set_trainable(groups)` and `fit_state()`.
  - Stop-gradients per tower (`trunk_grad`).
  - The new trainer is the first one to use all of these.
- **Gate A measures branch mechanics already** (`trainer/grad_report.py`). On the modular model:
  - The class heads' share of the trunk gradient is < 0.02 (A5).
  - The high and low gradients oppose each other (A6, cosine -0.76 to -0.96).
  - More than half the tower units are dead (A7).
  - The real 4 h arms found the cause of A6: the ordered means let the high / low rank terms invert the close mean.
    R4 with `heads.ordered_means false` fixes the close: rank IC from -0.044 to +0.068.
  - The selection metric (the mean of three targets) hid the inverted close. One branch's metric must not hide
    another's.
- **Timidity, measured on the real 4 h TEST rows** (R0 / R4, 2 seeds; `MyDrive/nig_timenet_runs/modular-rolling-r*`):

  | measure | R0 | R4 |
  |---|---|---|
  | sd(mu) / sd(y), close | 0.100 / 0.103 | 0.085 / 0.085 |
  | median abs(mu) / median abs(y) | 0.17 | 0.11-0.15 |
  | rows predicting a move above the round-trip cost 0.0016 | 0.34-0.36 | 0.22-0.26 |
  | median sigma / abs(y) | 2.4 | 2.7-2.8 |

  - Gate C t_sharp fails for both models (`mx-gates-001.md`).
  - The fold reports give `median_std_over_move` 6.7-14.5 for close.
- **The important nuance.** With a close rank IC near 0.07, the mean that minimises the squared error is about 0.07-0.1
  of the label sd. A small mean is partly the CORRECT answer to a weak signal, not fear.
  - Forcing the mean to be larger would break its calibration and the NIG uncertainty built on it.
  - So the cure is NOT a bigger mu. It is a separate decision branch whose loss is not shrunk by noise, plus an
    uncertainty loss that does not reward a wide sd (section 3.3).
- **No path labels yet.** The data processor builds the labels from the last-candle record over `horizon` bars
  (`data/targets.py`, `TargetSettings.horizon`, default 1). The closes of bars 1..K after the entry are not stored.
  - The rolling folds purge by `label_end` (`workflow/rolling.py`). A path label whose `label_end` is t + K bars is
    purged correctly with no new code there.
  - The embargo of 2 D covers K <= 12 bars at 4 h.
- **Speed today.** One real arm takes about 7 minutes on the T4 (94619 train windows, 183 batches of 512, 8 epochs, 2
  seeds; R4: 244 s). The earlier profile gave 0.044 s per batch (B-008). The deferred speed research is appendix A of
  the modular plan.

## 3. Design: the trainer built like the data processor and the model

The shape is the same as `data/` and `model/modular/`:
- strict frozen settings (`TrainerSettings`, dotted-key `updated`, round trip);
- registries (one function, one registration line, rule G8);
- a plan of named stages;
- presets.

It lives in `trainer/` and keeps the workflow contract: `fit` returns `FitResult`, with checkpoints, `RunIdentity`,
resume and the selection metrics. Nothing in `workflow/` or `jobs/` needs to know which preset ran.

### 3.0 The owner's isolation rule (2026-12-06, verbatim intent)
"Each loss has its own branch, so that it reaches a region that no other branch's loss affects, and the trunk is
not affected by them." So, by default in the branched preset:
- **Every objective owns exactly one branch** (a set of the model's parameter groups). No two objectives share a branch.
- **An objective reads other branches' outputs only detached.** For example, the uncertainty loss reads the mean
  detached, and the mean loss reads the evidence detached. The trainer does this, not the model.
- **The trunk (stem, trunk, regime, router, experts) is trained only by its own objective,** the sample difficulty
  (O-9). Every tower reads the trunk with `trunk_grad` 0.
- **One tower per target and head group** (`towers.mean.close`, `towers.mean.high`, ...). The close mean's branch is
  then not shared with high or low, the conflict that inverted the close mean (`mx-real-4h-001.md`). This is a model
  setting.
- **The audit is exact.** On one batch, each objective's gradient on every parameter group outside its branch must be
  None or exactly 0, or the fit refuses to start. A shared parameter is an error, not a warning. `pcgrad` and
  `trunk_owner` become unnecessary under this rule; they stay possible switches, not built now.
- **Experts:** with the towers detached, the experts and the router learn only from the trunk objective, so it reads
  the expert stage's output when experts are on.

### 3.1 Objectives and branches (owner request 1)

An **objective** is one registry entry. It declares:
- `reads`: the output keys and labels it reads;
- `branch`: the model branch it trains (a name of `model.param_groups()`, such as `towers.mean`, `trunk` or
  `decision`);
- its weight and schedule;
- its own optimizer group: lr, weight decay, gradient clip and warm-up.

The branches are separated in three layers:
1. **In the model (exists):** stop-gradients per tower (`trunk_grad`). An objective reaches the trunk only if its
   tower lets it.
2. **In the optimizer:** one parameter group per branch, each with its own lr, clip and schedule. A branch whose VAL
   metric stops improving is frozen (`set_trainable`) while the others keep learning. This is per-branch early
   stopping; today one stop decides for every head.
3. **A gradient audit at the start of every fit (new):**
   - On one batch, the gradient of each objective is taken with respect to each branch (`torch.autograd.grad`).
   - The result is written as a table: the gradient norm of every objective in every branch.
   - The fit refuses to start if an objective reaches a branch it did not declare.
   - So "each loss has its own branch" is checked on every run, not assumed.

**The default is still ONE backward per step.** The stop-gradients already give each loss its branch, at the cost of
a single backward. A separate backward per objective is a switch, needed only where two objectives share parameters
and must not mix.
- `pcgrad`: projects out the conflicting component, for the A6 kind of conflict.
- `trunk_owner`: only the named objective updates the trunk, which is owner O-9 taken literally.
- Both are balancer registry entries next to today's `equal_grad_norm`, and are measured by gate A.

Kendall weighting stays a balancer for the `legacy` preset only. With separate branches, each branch has one loss and
needs no weight against the others.

**Selection.** Each branch has its own selection metric:
- the mean branch: close rank IC;
- the decision branch: the VAL book;
- the uncertainty branch: sd vs abs(error) Spearman.

The run-level metric is the MINIMUM of the branches' normalised metrics, not the mean. This is H11 of
`mx-real-4h-001.md`: R1-R3's negative close would have been refused on VAL.

### 3.2 The decision branch (the model's part of the timidity fix)

- **A new head group in the modular model: `decision`.** It has its own tower. Its trunk gradient is a setting, 0 by
  default.
- **What it outputs:** three logits per row, for `long`, `short` and `flat` (no trade).
- **It does not touch `mu`.** The mean stays the calibrated estimate, and the decision branch learns to act.
- **This is model work.** It is built in `model/modular/` like any tower, and it reads nothing from the trainer
  (rule 3.6 of the model plan).

### 3.3 Losses that do not breed timidity (owner request 2)

Each item is a registry entry, off unless a preset turns it on, and measured by the timidity metrics in MT0.

| entry | branch | what it does | why it is not timid |
|---|---|---|---|
| `payoff` | decision | expected payoff of the soft position, sum over sides p_side * (side return - cost). Flat pays `-flat_cost` | linear in the return: a wrong call costs its loss, not its square, so noise does not shrink the call. Flat is allowed but not free: it is chosen only when both sides look worse than `flat_cost` |
| `path_direction` | decision | section 3.4 | a wrong first bar that recovers costs little |
| `dead_zone` | decision, mean | rows whose abs(move) is below the round-trip cost carry no direction penalty (weight 0 or abs(y) / cost) | the model is not punished for coin-flip rows, which is most of what teaches it to hedge |
| `crps_t` | uncertainty | the closed-form CRPS of the Student-t predictive of the NIG, in place of or next to the NLL | the NLL can buy a lower loss with a wider sd; the CRPS charges for width directly, so a needlessly wide sd costs |
| `evidence_reg` weight | uncertainty | today's NIG regulariser weight becomes a branch setting | it inflates the sd on every error |
| `spread_floor` | decision | penalises a batch whose decision scores have a spread below a floor (the scale is detached, as in `direction_balance.py`) | it blocks the collapse to "always flat" or "always 0.5" without forcing a side |

**Not done: inflating the mean.** For example, a loss on sd(mu) / sd(y), or rewarding a large abs(mu) directly. It
would make the mean wrong (section 2).

**Timidity measured, not assumed (MT0):**
- the share of rows with an expected move above the cost;
- sd(mu) / sd(y) against the IC-implied level, rank IC × sd(y), which is the calibrated size;
- the share of rows the decision branch leaves flat;
- t_sharp and coverage.

A cure counts only if the calibrated measures stay where they were and the decision branch trades more often, with a
VAL book that does not get worse.

### 3.4 The path-aware direction loss (owner request 3)

**Labels (data processor, MT5).**
- For each row: r_k = c_k / e - 1 for the next K bars, where e is the entry (the window's last close) and c_k is the
  close of bar k.
- Stored as `path_close_1..K`, with `label_end` = t + K bars.
- Optional: `path_high_k` / `path_low_k`, for a recovery measured by touch instead of close (decision D3).

**Recovery bar.** For a side s (+1 up, -1 down), k*(s) is the first k in 1..K with s · r_k > θ.
- θ is 0, or the round-trip cost (decision D4).
- If no bar in 1..K qualifies, k*(s) = never.

**Penalty schedule.** w(k) is chosen by the owner (decision D2). A proposed default for K = 5:

| right at | bar 1 | bar 2 | bar 3 | bar 4 | bar 5 | never within K |
|---|---|---|---|---|---|---|
| penalty w | 0 (or a reward) | 0.25 | 0.5 | 0.75 | 0.9 | 1.0 |

Bar 1 is the forecast bar (the O-8 horizon, 4 h). "The next candle fell and the third rose above the entry" is read
as: bar 1 is wrong and bar 2 recovers. Decision D2 confirms the numbering. Options:
- `w(k) = ((k-1)/K)^γ`, with γ < 1 to punish an early recovery more and γ > 1 to punish it less;
- the penalty times the adverse excursion before the recovery (how deep it went against the call), so a deep dip
  costs more than a shallow one.

**Loss.**
- Expected penalty of the soft decision: L = p_long · w(k*(+1)) + p_short · w(k*(-1)) + p_flat · flat_cost.
- A correct immediate call can carry a reward instead of 0: w(1) = -ρ · abs(r_1). This is the owner's "encourage the
  model when it is right".
- L is linear in the probabilities, so the model is pushed to choose, not to sit at 0.5. `flat_cost` is the only
  route to abstaining.

**Leakage guard.**
- The label reads K bars ahead. A unit test plants a future spike at bar K + 1 and checks that it changes no label.
- The fold split is re-checked with `check_split_purity` on `label_end`.

**Known-answer check (MT7).** A synthetic env E6 with planted paths: one class of rows dips and then recovers at a
known bar, another never recovers. Expectations:
- The loss ranks the planted rows in the planted order.
- A model trained with it takes the "recovers at bar 2" rows and leaves the "never" rows.
- It does this before any real-data arm (the project's known-answer rule).

### 3.5 Fast training (owner request 4)

Each item is a `speedups` registry entry with a parity check. Every speed-up runs the same arm with it on and off.
- An exact speed-up keeps the VAL metrics within 1e-6.
- A numerical one (fp16) keeps them within the seed spread.

Ordered by expected gain per effort. The gains are the research's estimates, measured in MT3.

1. **Profile one epoch first** (`torch.profiler`): data, forward, backward, step. The baseline to beat is about 7 min
   per arm, 0.044 s per batch.
2. **The whole split on the GPU, batches by index.** No per-batch host slice and copy. Exact.
3. **Fused AdamW and `torch.compile`.** The default mode first, then CUDA graphs with static shapes, `drop_last` and no
   `.item()` in the step. `steps_per_execution` already batches the log reads.
4. **fp16 autocast and GradScaler on the T4, bf16 on L4 / A100.** The NIG heads and the losses stay float32.
5. **Several seeds in one process.** The models are stacked with `torch.func` (`stack_module_state`, `vmap`): two seeds
   for about the price of one.
6. **Frozen-trunk feature cache, for loss research.** The trunk is trained once and its `h` saved per row. Branches
   and losses are then trained on the cached `h` in seconds per epoch, so MT4-MT6 can try many loss settings before
   any full run.
   - What a cached run says is only about the branch.
   - A winner is confirmed by a full run.
7. **Less work per question.**
   - Successive halving across arms: half of the arms stop after 2 epochs.
   - A short proxy fold.
   - Early stop on the VAL slope.
   - Every arm ended at its last epoch (8), so the epochs are measured, not assumed enough.
8. **Larger batch with lr warm-up and scaling** (1024-4096). This is a numerical change: it is checked on the VAL
   metrics like fp16.

Not for this project now: model / pipeline parallelism, FSDP / ZeRO, FP8, activation checkpointing, gradient
accumulation. Memory is not the limit.

## 4. Order of work

| step | what | done when |
|---|---|---|
| MT0 | Timidity metrics in the test and panel reports (section 3.3), and the one-epoch profile | read on R0 / R4 of the 4 h runs; the numbers of section 2 are reproduced by the code |
| MT1 | Skeleton: registries (objectives, branches), the objectives config, presets. `legacy` = today's code path, untouched: a config without objectives runs exactly as before, so parity holds by construction; the old switches are removed only after the branched preset is proven | the existing trainer tests pass unchanged; G5 still holds (one `Trainer`) |
| MT2 | Branches: declared branches, the start-of-fit gradient audit, per-branch optimizer groups, clip, lr, logs, per-branch early stop, minimum-of-branches selection | the audit refuses a loss that reaches an undeclared branch (test); gate A runs on the new preset |
| MT3 | Speed-ups 2-5 of section 3.5 | each passes its parity check; time per arm measured on the T4 |
| MT4 | Model: the `decision` head group (modular), plus the `payoff`, `dead_zone` and `spread_floor` objectives | E1 / E5 known answers: the decision branch takes the planted side |
| MT5 | Data: `path_close_1..K` labels (and touch labels if D3), `label_end` = t + K | leakage test; purity check; the artifact re-published with its fingerprint |
| MT6 | The `path_direction` objective and the `crps_t` uncertainty objective | unit tests of the schedule; the loss's ranking on hand-made paths |
| MT7 | E6: planted recovery paths (known answer) | the trained model separates "recovers at bar 2" from "never" |
| MT8 | The frozen-trunk cache and stacked seeds (speed-ups 5-6) for loss research | a cached branch run reproduces a full run's branch metrics within the seed spread |
| MT9 | Real 4 h arms, pre-registered: R4 against R4 + decision branch (payoff), against R4 + decision branch (path_direction) | read with rule C7; the 7-fold walk-forward decides |

**Why this order.**
- The metrics come first (MT0), so the cure is judged against a measured illness.
- Parity comes before any new behaviour (MT1), so a change in a result is never the rewrite's.
- Speed comes before the loss research (MT3), because MT4-MT9 need many arms.
- The known answers (E1 / E5 / E6) come before real data (rule C6).

## 5. Risks and how each is watched

- **The rewrite changes results silently.** The `legacy` parity test to 1e-6 (MT1); the old code is removed only
  after it passes.
- **The decision branch overfits** (the model memorises, B-038). It gets the per-branch train-VAL gap in every report,
  per-branch early stop, and a small tower.
- **A linear payoff loss is noisy on fat tails.** Clip the return at the train 1 % / 99 % quantiles (a setting);
  `dead_zone` removes the noise rows.
- **The path label leaks.** The bar-K+1 spike test, the purity check, and `label_end` in the prediction table.
- **fp16 changes the NIG numerics.** The heads and losses stay float32; parity within the seed spread or the speed-up
  stays off.
- **A cure that only looks brave** (more trades, worse book). The acceptance rule of 3.3: calibration unchanged, VAL
  book not worse.

## 6. Owner decisions (closed 2026-12-06: every proposal below accepted)

| id | question | proposed |
|---|---|---|
| T-1 | Rebuild the trainer in place (new `Trainer`, `legacy` preset with parity), or keep extending today's trainer? | rebuild in place (G5 allows it: still one trainer) |
| T-2 | Path-loss numbering and weights: is "the third candle" bar 2 (one bar late) or bar 3 after the entry? The weights w(k)? | bar 1 = the forecast bar; w = 0 / 0.25 / 0.5 / 0.75 / 0.9 / 1.0 for K = 5 |
| T-3 | Recovery by the close of a bar, or by a touch (the bar's high / low crosses the entry)? | close (a touch is easier and less certain to be tradeable) |
| T-4 | The recovery line: the entry itself, or the entry plus the round-trip cost? | entry plus cost (a recovery that does not pay the cost is not one) |
| T-5 | May the model say "flat" (no trade), at a cost? | yes, with a small `flat_cost` measured on VAL |
| T-6 | K, the path length? | 5 bars (20 h at 4 h) |
| T-7 | May a speed-up change the numbers within the seed spread (fp16, a larger batch)? | yes, each with its parity check |
