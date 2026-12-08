# Training speed plan (owner 2026-12-07: an L4 runtime is coming; use what large-model training uses, split the work to run in parallel)

Goal: a 7-fold x 4-seed rolling study (today about 5-6 h on a T4 with 2 processes) in under 1 h on one L4, the
model and its results unchanged except where a lever says otherwise. The owner allows the new training to differ from
the old one if it is not worse.

## What the numbers say first
- The model is small (d_model 128, 4 layers, towers of width 64; about 1 M parameters, a few MB), the batch is 512
  rows of 32 x 18, about 190 steps an epoch, 8 epochs, 14 fold x seeds a study.
- GPU utilisation on the T4 is 25-40 % with one or two jobs: the time is not in the GPU's arithmetic but in launch and
  Python overhead, host-device copies and the per-fold work around training. Large-model tricks that cut arithmetic
  (tensor / pipeline / expert parallelism across GPUs) do not apply: the model fits one GPU many times over, and
  splitting it would add communication. What applies is the other half of their toolkit: keep the GPU fed, fewer and
  larger kernels, lower precision, and many independent jobs side by side.
- `doctor.bench` (this plan's first step) measures one fold phase by phase and the train step alone; the order below is
  set by its numbers.

## Measured (T4, W2's recipe, last fold, `doctor.bench --steps-only`, 2026-12-07)
- **The step is CPU-bound about 3 : 1.**
  - Over 10 profiled steps: CPU 196 ms a step, GPU work 61 ms.
  - A step is 147-185 ms (another job shared the GPU), of which the forward is 18-22 ms.
  - One step dispatches about 3100 ops (1600 forward + loss, 1300 backward, the rest clipping / optimizer / EMA)
    and launches about 3800 kernels.
  - Grad clipping runs once per branch (14 times a step).
- **Already in (no numerical change):** fused AdamW, foreach EMA, sync-free group ids (60 syncs a step to 1), data on
  the device when it fits. The step went from about 185 to 147 ms with data on the device.
- **No gain on the T4:**
  - fp16 autocast: 4400 kernels, the casts add more than they save; bf16 needs the L4.
  - `torch.compile` of the model alone: 3256 kernels and no faster. Most ops are in the loss and backward, not the
    model.
- **Where the time goes:**
  - The 1600 forward + loss ops by site: the trunk 196, towers 65, the evidential loss about 250, the rank loss
    about 150, group ids about 80.
  - Everything is small (rows about 520 a step).
  - Hence the levers that cut per-op overhead or run many steps at once: compile the whole loss (5b), parallel
    workers (1), larger batches (7).

## Levers (each behind a setting, each measured with `doctor.bench` before it becomes the default)
1. **Parallel fold x seed workers on one GPU** (`jobs.rolling --workers N`): the rolling job already lets several
   processes share one study (`rolling.fold_ids` / `seeds`); a launcher splits the 28 fold x seeds over N processes,
   the last one writes the summary. No numerical change. On the L4 (24 GB VRAM, high-RAM runtime) N = 4-8; CUDA MPS
   lets the processes' kernels overlap.
2. **Data on the device once**: the fold's train / val / test tensors move to the GPU at the start (a few hundred MB),
   batches are gathered there. No numerical change.
3. **Fewer host syncs and fused updates**: fused AdamW, a foreach EMA, no `.item()` inside the step. Same math.
4. **Mixed precision**: bf16 autocast on the L4 (Ada), TF32 matmuls; fp16 is not used (needs a scaler, T4 only).
   Small numerical change: one fold checked against fp32 (rank IC and the book).
5b. **DONE, `TrainSettings.compile`: torch.compile of the whole forward + loss** (`doctor.bench --compile-loss`; AOT autograd compiles the
   backward with it). The first try broke the graph at the fitted-state checks (fixed: skipped while compiling, `is_compiling()` first so
   no guard is made). Measured on the T4 with no graph break: step 147-197 -> 73-90 ms, kernels 3794 -> 1639-1803;
   the first compile takes about 2 min a process (the inductor cache on disk serves the next processes).
5. **torch.compile** of the model (and CUDA graphs where the batch shape is fixed; whole-timestamp batches vary in
   size, so they are padded to a fixed size with zero-weight rows).
6. **Several seeds in one model call** (`torch.func` stacked parameters + `vmap`): K seeds trained as one batched model.
   For a small model this is the largest single-process gain, but it touches the trainer deeply (objectives, branch
   clipping, EMA, loss balancer). Built only if 1-5 leave the GPU idle.
7. **Larger batch with a scaled learning rate** (2048-4096): fewer steps. This changes training, so it is an arm,
   judged by the usual accept rule against the base.
8. **The work around training**: larger evaluation chunks, outputs written locally and copied to Drive once, tables
   nobody reads not written. As the bench shows.

## The L4 bring-up (`l4_bench.sh ARTIFACT`)
- It records the machine (cores, RAM), then the step: base, bf16, compiled loss, compiled loss + bf16.
- Then 2 / 4 / 6 / 8 bench processes at once, with and without CUDA MPS. The worker count is where N / step time
  stops rising.
- Then `docs/jobs/modular-rolling-w2f-001.json` with that worker count.
  - It runs W2 on seeds 0-3 in one study: workers, bf16 where the GPU has it, no battery tables.
  - It is read with `readers/seeds4.py W2F_OUT W2F_OUT`.
- **The fast path is kept if:**
  - its avg4 is within round 9's W2 avg4 interval ([+0.004, +1.54] % a day);
  - each seed's pooled book is within the four W2 seeds' range widened by their spread (-0.17 .. +1.61).
  - The seeds' outputs are not bit-equal to the old ones (bf16, different summation order); the check is that the
    study's answer does not move.

## Order
bench on T4 now -> 2, 3, 8 (no numerical change) -> 1 (workers) -> 4, 5 -> bench on the L4 -> 6 / 7 if worth it.
A study re-run with the fast path (W2 on 4 seeds) is the check that the results hold.
