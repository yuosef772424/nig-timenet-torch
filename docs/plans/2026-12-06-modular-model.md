# Plan — A modular model: towers with their own losses, routed experts, a Bayesian layer (owner task 2026-12-06)

Status: MX1, MX2, MX3, MX5, MX6, MX8 built and merged (2026-12-06, two Sonnet builder agents in worktrees, reviewed by the lead); the model is ready for training: every workflow path runs it (run steps, health, test, battery, panel report with the per-regime reading, rolling folds, gates, checkpoint restore), the stem has the panel input `relative`, job files `modular-rolling-smoke-001` / `modular-gates-001`. MX7 on E5, rounds 1-3 read (`docs/results/mx7-e5-001.md`): the panel recipe reads regime 0 at ~0.85 of the oracle; regime 1 is fitted on TRAIN but not out of sample in any arm, experts included (next: H7 regime given, H8 more episodes). Next: the Colab smoke, the gates, then MX4 / MX7 on the real 4 h split (O-8). Steps MX0-MX9 below; ROADMAP "Now" row N11 points here. Rule A2: this plan is merged to
`main` before the first MX step session starts.

## 1. What the owner asked (2026-12-06, translated)

1. **Several experts, the model picks some of them** (like DeepSeek's mixture of experts): the pattern in crypto is
   weak, so one model does not generalise; several experts can each take one pattern / regime.
2. **Separate the training**: the trunk ("root") has its own objective (owner examples: confidence or uncertainty as
   a measure of how good the data are); other parts have their own losses, read the trunk and have their own layers
   to find their own patterns. One loss must not drive the gradient of the whole model, because the signal is weak:
   the uncertainty loss does not send its gradient into the trunk and has its own layers; the same for confidence,
   the classification target and the regression target.
3. **A flexible structure** so the methods of large models can be applied later (several models trained at once,
   gradient accumulation, ...). **The speed-up experiments are DEFERRED** (owner, same day): build the architecture
   first; the research done for them is kept in appendix A.
4. **A real Bayesian layer** in the project, to find out how much it is worth.
5. **The model is built the way the data processor is built** (`src/nig_timenet_torch/data/`): section 3.

## 2. Facts from the read of the code and the results (what the plan builds on)

- The model memorises: in `baseline-002-s0` every head's val NLL rises after epoch 1 (B-038, `docs/results/baseline-001.md`
  section 8), at d_model 16, 2 layers (the registry default). More capacity (experts) is a risk before it is a gain:
  every MX arm reports the train-val gap per epoch.
- The trainer sums the losses of the output dict and does ONE backward (`trainer/trainer.py::compute_losses`). So a
  loss reaches a parameter only through the graph: a stop-gradient inside the model is enough to give a head "its own
  loss". `model/nig_layers.py::grad_scale` and the FX2 switch `nig_trunk_grad` (`model/builder.py:118`) already do this
  for the NIG heads as a whole. No second trainer is needed (rule G5).
- The trainer already adds `model.regularization_loss()` when the model has it: the hook for a Bayesian KL term.
- beta-NLL (`trainer/tasks.py::_beta_nll_weighted`) already exists: the known fix for the NLL's mean gradient being
  scaled down on noisy rows.
- Gate A (`trainer/grad_report.py`) already measures the share and the conflict of the heads' gradients in the trunk
  (A5 / A6): the measurement that decides whether separating the losses is needed.
- Confidence today is trained on the batch's own |error| with a forced spread (B-005). Because the model memorises,
  training-row errors are small and not those of new rows.
- DY1 (`docs/results/dy1-daily-001.md`): the daily absolute-loss arms' money is market timing; the rank-loss panel
  picks coins but does not time; the worst picks are high-beta alts on crash days. Two abilities, two models, a
  regime dependence: the case for experts is real, and also the case that it must be MEASURED (section 5, MX0).
- The model plugs in through `ARCHITECTURES` + the output-dict contract (`docs/model_plugin_howto.md`,
  `model/contract.py`); `Trainer`, `predict_table`, metrics and the health report run unchanged for a new architecture.

## 3. Design: the model built like the data processor

The data processor (`data/`) has five traits; the modular model copies each:

| Data processor (`data/`) | Modular model (`model/modular/`, new) |
|---|---|
| `DataSettings`: one strict frozen dataclass per section, unknown keys raise, `updated({"dotted.key": v})`, JSON round trip (`data/settings.py`) | `ModularSettings`: sections `stem`, `trunk`, `regime`, `router`, `experts`, `towers`, `heads`, `routing`, `bayes`; the same strictness, `updated`, round trip (`model/modular/settings.py`) |
| A registry of feature families: one function + one decorator line, metadata `order` (`data/custom_registry.py::CUSTOM_FEATURES`) | Stage registries: `STEMS`, `TRUNKS`, `REGIME_INPUTS`, `ROUTERS`, `EXPERTS`, `TOWERS`, `TRUNK_OBJECTIVES`; a component = one class + one `register` line (rule G8) |
| `Bars`: the one view every family reads and writes columns into | `Flow`: the one dict of named tensors every stage reads and writes (`x`, `tokens`, `h`, `regime`, `gates`, `z.<tower>`, outputs); every Flow entry is a probe point for `model/probe.py` automatically |
| Two passes (light first pass for cross-asset columns, then per coin) and `skipped_assets` with a reason | Two passes: build (each stage declares what it reads / writes and its width; widths are inferred in order, a missing input raises with the stage name) then forward; `describe()` returns the stage table (name, reads, writes, parameters, trunk-gradient factor), written into the run summary |
| Presets: named dicts of dotted overrides, composed in order (`data/presets.py::preset("hourly_4h_closed", ...)`) | Presets: `preset("small")`, `preset("small", "coupled")` (every tower sends its gradient into the trunk), `preset("small", "moe4")`, `preset("small", "bayes_last")` ... |

The modular model is ONE new architecture, `modular`, registered in `ARCHITECTURES` (`model/architectures.py`). The
default architecture stays `nig_timenet_v2` (rule B1: nothing changes until an owner decision). Output keys come
from `HEAD_REGISTRY` only (rule G1); no branching on a mode name, behaviour comes from the registries (rule G2);
`model/` imports nothing from `workflow/` (rule G7).

### 3.1 A clean new model, not a copy of `nig_timenet_v2` (owner decision 2026-12-06)

Owner, 2026-12-06: the new structure must be GOOD; compatibility with the old model is not an obligation, because the
old updates and steps must not pile up on the new one. Compatibility code is written only when a merge between the
two needs it. So:

- `modular` is built from its own components (stem, trunk, towers, heads); it does not wrap `NigTimeNetV2`, does not
  inherit its switches (FX1 / FX2 / P-numbers, Keras attribute names) and has no bit-for-bit equivalence test with it.
  Low-level parts that are plain math (the NIG floors, `NIGUncertainty`, the registry primitive, `grad_scale`) may be
  reused; anything carrying old switches is not.
- The ONE adapter is the boundary contract (`docs/model_plugin_howto.md`): the HEAD_REGISTRY-named output dict
  (assembled through `heads.nig_outputs` / `class_outputs`), `head_modules()`, `default_probe_points`,
  `activation_points`, `regularization_loss()`, `nig_targets`, and the train-fitted state through `fit_scalers`
  (`InputScaler`, `FittedScale`, `fit_from_inputs`). Through it the same `Trainer`, `predict_table`, metrics, health
  report and battery run unchanged (rule G5: one trainer).
- The baseline arm of every MX experiment is the `modular` model with the switch under test off, on the same commit;
  `nig_timenet_v2` runs beside it as a reference row, not as the anchor.

### 3.2 Towers and the gradient-routing table (owner request 2)

- A **tower** is a small stack of layers between the trunk and a head group: `mean` (the NIG mu of every target),
  `uncertainty` (NIG nu / alpha / beta), `confidence`, `class`, `aux`. Kinds: `identity` (today), `mlp` (depth,
  width, dropout), `bayes_linear` (section 3.4). Each tower lists the Flow entries it reads (`h`, `regime`, the raw
  window statistics, ...).
- **Routing table** (`routing.<tower>.trunk_grad`, default 1.0): the factor of `grad_scale` at the tower's input.
  0 = the tower's loss never reaches the trunk, only the tower ("a loss of its own"); between 0 and 1 = a damped share.
  `routing.<tower>.reads_detached` lists the inputs the tower reads without gradient. Because the trainer does one
  backward of the sum, this table alone decides which loss updates which parameters. A test asserts it: with
  `trunk_grad` 0, the gradient of that tower's loss with respect to every trunk parameter is exactly 0.
- **The NIG split**: today one `NIGHead` gives (mu, nu, alpha, beta) from one input. With towers, mu comes from the
  `mean` tower and (nu, alpha, beta) from the `uncertainty` tower; the NIG loss is unchanged, but its (nu, alpha,
  beta) gradient lands in the uncertainty tower only when its `trunk_grad` is 0. The mean's NLL gradient is still
  scaled by the predicted precision: the arm "mean tower with beta-NLL" (existing `beta_nll`) is part of MX4.
- **The trunk's own objective** (the owner's "root with its own function"): a registry `TRUNK_OBJECTIVES` whose
  entry adds a head on `h` and a loss that trains the trunk directly. Candidates: `difficulty` (predict
  log |residual| of a model-free ridge fitted on TRAIN: how hard the row is, the owner's "data quality"),
  `realised_vol` (next-horizon realised volatility), `none` (default). **Warning written into the arm**: a trunk
  trained mostly by a difficulty / volatility target learns volatility, which is easy and strong in crypto, and may
  crowd out the weak direction signal; the arm is judged on the mean head's rank IC and T-profit, not on the trunk
  loss.
- **Confidence on held-out residuals** (two-stage, MX3): stage 1 trains stem, trunk and the mean tower on TRAIN-A;
  stage 2 freezes them (`FitSettings.trainable`: module-name prefixes, default "all") and trains the confidence and
  uncertainty towers on TRAIN-B, a later purged slice of TRAIN (rule D2: purge by `label_end` + embargo), where the
  residuals are those of rows the mean never saw. Two `Trainer.fit` calls in one run step, no second trainer. Option:
  K = 2 cross-fitting (A/B, then B/A).

### 3.3 Regime inputs, router and experts (owner request 1)

Built after the towers work (section 4), on DeepSeek-MoE's design, scaled to this model:

- **Per row, not per token.** A row is (coin, timestamp); the regime is a property of the row. Experts sit after the
  trunk, before the towers (variant A); per-tower experts (variant B) only if A shows specialisation.
- **Shared + routed experts.** `experts.n_shared` (default 1, always on: what every regime shares) +
  `experts.n_routed` (2-8, small: each routed expert sees only part of the rows, and the signal is weak) +
  `router.top_k` (1, 2, or `dense` = soft weights on all). Expert kind: `mlp` on `h`.
- **Dense computation.** At this size every expert is computed for every row with stacked weights and one `einsum`
  (no dispatch, no token dropping, no capacity factor). The same stacked-weights layer later trains several models
  at once (deferred speed-up, appendix A): one building block, two uses.
- **Router inputs** (`REGIME_INPUTS`): selected regime features from the input window (realised volatility, the
  market channel's move, breadth, the coin's beta to the market) and optionally `h` detached. A guard test: the router
  never reads the group channel, a coin id or a time feature (they would let it route by memorised identity, H-M2 of
  the protocol, section 5).
- **Balance without an auxiliary loss** (DeepSeek-V3): a per-expert bias added to the router scores for top-k
  SELECTION only, updated after each training step by `bias += gamma * sign(mean load - load_e)` (a buffer, no
  gradient; updated in the training forward under `no_grad`, never in eval). Optional: a small sequence-wise balance
  loss and the router z-loss (`router.z_loss`, default 0), only if MX7 sees a collapse.
- **Known-regime baseline**: router kind `fixed_regime` routes by a hand rule (market volatility tercile, market up /
  down); learned routing must beat it to be kept.
- **Diagnostics** (in the prediction table through the schema, not literal names): gate weights per row; per epoch
  the expert load, router entropy, dead experts; at reading time the mutual information between the chosen expert and
  the regime groups of the error map (`docs/PHILOSOPHY.md` section 3), the error map per expert, and the selective
  use "trade only rows the router sends clearly to one expert / where the experts agree".

### 3.4 The Bayesian layer (owner request 4; owner 2026-12-06: a REAL Bayesian layer, not MC dropout)

- **`BayesLinear`**: a linear layer with a mean-field Gaussian posterior on every weight and bias
  (q(w) = N(m, softplus(rho)^2)), a Gaussian prior N(0, `prior_sd`^2), and the closed-form KL(q || prior). Its KL
  divided by the number of TRAIN rows (set by the train-fitted hook `fit_from_rows`, so the ELBO is per row) is a
  named model loss term (section 3.6), with `kl_warmup_epochs` handled by whoever trains.
- **Training**: the local reparameterisation trick (sample the pre-activation, not the weights: one noise draw per
  row, low variance) gives the ELBO's expected log-likelihood term.
- **Prediction, no sampling**: for the LAST layer the predictive is exact: with z the layer input, the output is
  Gaussian with mean m.z + m_b and variance (sigma^2).(z^2) + sigma_b^2. That variance IS the epistemic variance of the
  mean (uncertainty over the weights). In eval mode the layer returns the mean and this variance analytically; no
  Monte Carlo, no dropout.
- **Where**: the last layer of the mean head (`heads.mean_layer = "bayes"`), so each target's mean has an exact
  epistemic variance; and a tower kind `bayes_mlp` (every Linear Bayesian) for the arm "Bayesian tower". The NIG
  aleatoric part (beta / (alpha - 1)) is kept; the output key `y_{t}_epistemic` carries the Bayesian epistemic sd when
  the Bayesian mean layer is on (the run record says which).
- **Compared against** (MX9): NIG's own epistemic (today) and the seed ensemble's spread (free: the seeds of every arm
  exist). MC dropout is NOT built (owner). Accept rule (written before reading): the Bayesian epistemic sd (a) rises on
  rows unlike TRAIN (later walk-forward folds, coins listed after the train end, the extreme regime deciles; on E5 /
  E4 the rows of the rarer regime) on every seed, and (b) a filter fitted on VAL that drops the highest-epistemic rows
  raises the net profit per trade on TEST beyond the CI, against the same filter on NIG's epistemic and on the ensemble
  spread. Gates B and C of the protocol as health checks first.

### 3.5 What the plan does NOT change

The default architecture, the trainer's loop, the data artifact, the selection metric, the evaluation battery. No
speed-up (owner: deferred). TR1 / TR2 / T6 keep their places in the ROADMAP.

### 3.6 The model does not adapt to today's trainer (owner 2026-12-06)

The trainer will be rewritten later. The model is therefore designed for itself, and states what any trainer needs
through a small, trainer-agnostic interface; the current `Trainer` is served by thin adapters only:

- `extra_losses() -> {name: scalar}`: every module with an `extra_loss()` method contributes a named term (the router
  z-loss, the Bayesian KL / n_train, ...); today's `regularization_loss()` is the adapter (their sum).
- `param_groups() -> {group: [parameters]}` (stem, trunk, regime, router, experts, each tower, each head group, the
  trunk objective) and `set_trainable(groups)`: what a two-stage or per-group schedule needs (MX3), without the model
  knowing how it is trained.
- `fit_state(x_train, y_train)`: today `scalers.fit_scalers` (the train-fitted state: input scaler, label scale,
  ridge, fixed-regime edges, n_train of the Bayesian layers).
- The output dict, `head_modules()`, `default_probe_points` stay as the contract with evaluation.

The two-stage training of MX3 (confidence / uncertainty on held-out residuals) is therefore NOT built into today's
trainer: MX3 builds the model side (groups, freezing) and the schedule waits for the new trainer.

## 4. Order of work and why

Towers before experts: towers are a small change on top of a working switch (`nig_trunk_grad`), they answer the
owner's second request directly, and an expert design needs to know which losses should reach which parameters.
Measurement before code for the experts: a model-free check (MX0) and a known-answer environment (MX5) come first,
because added capacity in a model that memorises after one epoch can only be justified by evidence.

| Step | Type, size, agent | What | Done when | Needs |
|---|---|---|---|---|
| MX0 | `exp`, S, researcher | Model-free and gradient readings, no new model code: (a) on the real TRAIN / VAL rows (the daily DY1 rows and the 4 h rows), a pooled ridge against a ridge per regime (market volatility tercile; market up / down; coin beta tercile) and against a pooled ridge with regime interactions; per regime the VAL rank IC with a day-block CI; (b) Gate A (A5 / A6) on the baseline configuration on E1, E4 and E3p, 3 seeds: the cosine between the uncertainty, confidence, class and mean gradients in the trunk | results note `mx0-regimes-001.md` (under docs/results) with the seven C7 headings where an arm fails; it states whether a regime split beats the pooled ridge beyond its CI and whether the heads' trunk gradients conflict | - |
| MX1 | `feat`, L, builder | `model/modular/`: `settings.py` (the strict tree), `flow.py`, the stage registries, `assembly.py` (two passes, `describe()`), `presets.py`, stems / trunks / towers / heads with the gradient-routing table; architecture `modular` (section 3.1) | the boundary contract checked (`model/contract.py`), one `Trainer.fit` epoch and `fit_scalers` on a fixture; strictness tests (unknown key, unknown stage, missing input names the stage); the zero-gradient test of section 3.2; cards (B7), MAP, `docs/model_plugin_howto.md` section "How to add a stage"; the default architecture unchanged | A2 |
| MX2 | `feat`, M, builder | `TRUNK_OBJECTIVES` (`none`, `difficulty`, `realised_vol`); Gate A reports the per-tower trunk share | each new option's default leaves the MX1 model unchanged (B1) | MX1 |
| MX3 | `feat`, S-M, builder | The trainer-agnostic model interface of section 3.6: `extra_losses()` (router z-loss moved onto it; `regularization_loss` = the adapter), `param_groups()`, `set_trainable()`. The two-stage schedule itself waits for the new trainer (owner 2026-12-06) | frozen groups get no update in a step; extra_losses names every term; today's trainer unchanged | MX2 |
| MX4 | `exp`, M, researcher | Arms on one commit: S0 `preset("small", "coupled")` (every tower sends its gradient into the trunk, as today; `nig_timenet_v2` as a reference row); S1 towers with uncertainty and confidence detached; S2 = S1 + beta-NLL on the mean; S3 = S1 + trunk objective `difficulty`; S4 = S1 + held-out confidence (waits for the new trainer, section 3.6). Loop of `docs/PHILOSOPHY.md` section 2: E1 / E4 known answer, gates on 3 seeds, E3p / the daily slice, then 2-3 seeds on the real 4 h split (O-8) | results note with the train-val gap per epoch, rank IC per head next to its baselines, T-conf deciles, coverage, T-profit; failure reading (C7) for every arm that fails; a switch that moved a diagnostic the right way stays (off by default) | MX2, MX3 |
| MX5 | `feat`, M, builder | Known-answer environment E5 (`nig-envs e5`): the E4 panel with an observable regime variable and a planted signal whose sign or feature changes with the regime (pooled IC near 0, per-regime IC known); the oracle columns plus the true regime per row | the generator's oracle reaches its planted IC per regime; a pooled ridge scores near 0 and a ridge with the true regime interaction near the oracle (the environment tests what it claims) | MX0 (to choose the regime variables) |
| MX6 | `feat`, L, builder | `REGIME_INPUTS`, `ROUTERS` (`softmax_topk`, `dense`, `fixed_regime`), `EXPERTS` (`mlp`, stacked weights, `einsum`), shared experts, the bias balancer, optional z-loss; gate weights and expert load written through the prediction schema; the router-input guard test | with experts off the MX1 model is unchanged; with `n_routed` 1, `top_k` 1 and no shared expert the expert stage equals one `mlp` block (a reduction test); bias balancing test (an over-loaded expert's bias falls); the guard test fails on a planted coin-id input | MX2 |
| MX7 | `exp`, L, researcher | Arms: the best MX4 arm without experts; + `fixed_regime` router; + learned router with `n_routed` 2 and 4, top-1 / top-2 / dense; on E5, then E4, then the real 4 h split (O-8), >= 2 seeds | the arm table next to the baselines and the oracle; expert load, router entropy, mutual information with the regime groups; selective use by router confidence and by expert agreement (rules fitted on VAL); failure reading for every failed arm; the train-val gap per arm | MX4, MX5, MX6 |
| MX8 | `feat`, M, builder | `BayesLinear` (section 3.4: mean-field posterior, closed-form KL as a named extra loss, local reparameterisation in training, exact analytic predictive mean and variance in eval), `heads.mean_layer = "bayes"`, tower kind `bayes_mlp`; no MC dropout (owner) | default off leaves the model unchanged; the analytic predictive variance equals the variance over sampled weights (checked in the test only); KL equals torch.distributions' KL and is 0 when posterior = prior; gradients reach m and rho | MX2 |
| MX9 | `exp`, M, researcher | NIG epistemic vs the Bayesian last layer vs the seed-ensemble spread: gates B and C, then the accept rule of section 3.4 on the walk-forward folds | results note; the method kept (or none) with its inference cost; failure readings | MX8 (MX7 not required) |

MX8 / MX9 do not depend on the experts and may run beside MX5-MX7. Every `feat` step: a registered switch, off by
default (B1), a decision file for each new default, its tests, a card for each module it touches (B7), and
`python -m tools.close_step`. Every `exp` step: pre-registration first (`docs/PHILOSOPHY.md` section 2, step 1), the
protocol gates before full training (C6), >= 2 seeds per arm on one commit (C4), exploratory label (C5), the failure
reading for a failed arm (C7). Model work is led by the strongest model (A7); a subagent never designs a stage or
judges an arm (A4).

## 5. Risks and how each is watched

| Risk | Watched by |
|---|---|
| More parameters memorise faster (B-038) | train-val gap per epoch in every arm; experts small and few; the shared expert carries the common part |
| The router routes by memorised identity, not by regime | the router-input guard test; mutual information of the expert choice with the regime groups vs with coin id |
| Router collapse (one expert takes everything) | expert load per epoch; the bias balancer; z-loss as an option |
| Experts look good only on the synthetic E5 | E5 is a mechanism check; the decision is on the real split, walk-forward, T-profit |
| A detached uncertainty tower is worse calibrated (it can no longer shape the features it reads) | gate C coverage and T-conf of S1 against S0; the tower may read the raw window statistics |
| The trunk objective `difficulty` turns the trunk into a volatility model | the mean head's rank IC against S1 on the same seeds |
| The Bayesian layer under-fits or its spread is noise | KL warm-up; the accept rule compares it with the free seed ensemble on the same rows |
| `model/modular/` and `nig_timenet_v2` drift into two half-maintained models | `modular` is the line new model work goes into; v2 receives fixes only; a merge of the two gets its own compatibility code when it is needed (owner 2026-12-06) |

## 6. Owner decisions (closed 2026-12-06)

- **O-8 CLOSED** (owner, 2026-12-06): the MX arms are judged on real data at the **4 h** label horizon. E1 / E4 / E5
  and E3p still run first (they do not depend on it).
- **O-9 CLOSED** (owner, 2026-12-06): the trunk's own objective is **sample difficulty** (`TRUNK_OBJECTIVES`
  entry `difficulty`: the trunk predicts how hard the row is, log |residual| of a model-free ridge fitted on TRAIN
  rows only). Arm S3 of MX4 uses it; the warning of section 3.2 (a volatility-like target may crowd out the weak
  direction signal) stays part of the arm's reading.

## Appendix A — speed-up research (deferred by the owner, 2026-12-06)

Two research agents (Sonnet, web reading) reported on 2026-12-06; their reports were not re-checked by the lead and
every gain "for this model" in them is an estimate, not a measurement. Kept here so the deferred step starts from
them, not from zero. TR2 (input pipeline and step time) stays the ROADMAP step that owns this work.

What to try first when the speed-up work resumes, in order:

1. Profile one epoch (data / forward / backward / optimizer step; `torch.profiler`). 0.044 s per batch of 512 on the
   T4 (B-008) is slow for a model this size; launch overhead and the per-batch host-side slice and copy
   (`trainer/trainer.py:401`) are the suspects.
2. The whole training split on the GPU, batches by index (no per-batch copy).
3. Fused AdamW; `torch.compile` (default, then `reduce-overhead` / CUDA graphs: static shapes, `drop_last`, no
   `.item()` in the step).
4. fp16 autocast + GradScaler on the T4 (no bf16 / TF32 there), the NIG heads and the loss kept in float32; bf16 on
   L4 / A100.
5. Several runs per GPU at once (separate processes), then stacked models (a "model" dimension with `einsum`, the
   same layer as the MX6 experts) for seeds x arms.
6. Less work: successive halving across arms, early stop near epoch 1, short proxy folds; then a scaling curve
   (d_model 16 / 32 / 64 / 128 at equal steps) tuned small and transferred.

Not for this project: tensor / pipeline / expert parallelism across devices, FSDP / ZeRO, DualPipe, FP8, activation
checkpointing, gradient accumulation (memory is not the limit). Optimizers (Muon about 1.3x over a tuned AdamW
below 520M parameters in arXiv 2509.02046; Lion / Schedule-Free no reliable gain) wait for a later arm.

Sources named by the agents (not re-fetched by the lead): PyTorch tuning guide and ensembling tutorial
(docs.pytorch.org), PyTorch CUDA graphs blog, DeepSeekMoE (arXiv 2401.06066), auxiliary-loss-free balancing
(arXiv 2408.15664), DeepSeek-V3 (arXiv 2412.19437), ST-MoE z-loss (arXiv 2202.08906), Switch Transformer (arXiv
2101.03961), Llama 3 (arXiv 2407.21783), ZeRO (arXiv 1910.02054), Megatron-LM (arXiv 1909.08053, 2104.04473),
FlashAttention (arXiv 2205.14135, 2307.08691, 2407.08608), mu-P (arXiv 2203.03466), Chinchilla (arXiv 2203.15556),
critical batch size (arXiv 1812.06162), Shallue et al. (arXiv 1811.03600), optimizer benchmark (arXiv 2509.02046).
The "21 trillion parameter model" the owner mentioned: no published model of that size was found (the largest
published sparse models are M6-10T at 10T and Switch at 1.6T); parameter counts of GPT-4/5, Claude and Gemini are
not public.
