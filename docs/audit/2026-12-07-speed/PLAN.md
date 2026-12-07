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
5. **torch.compile** of the model (and CUDA graphs where the batch shape is fixed; whole-timestamp batches vary in
   size, so they are padded to a fixed size with zero-weight rows).
6. **Several seeds in one model call** (`torch.func` stacked parameters + `vmap`): K seeds trained as one batched model.
   For a small model this is the largest single-process gain, but it touches the trainer deeply (objectives, branch
   clipping, EMA, loss balancer). Built only if 1-5 leave the GPU idle.
7. **Larger batch with a scaled learning rate** (2048-4096): fewer steps. This changes training, so it is an arm,
   judged by the usual accept rule against the base.
8. **The work around training**: larger evaluation chunks, outputs written locally and copied to Drive once, tables
   nobody reads not written. As the bench shows.

## Order
bench on T4 now -> 2, 3, 8 (no numerical change) -> 1 (workers) -> 4, 5 -> bench on the L4 -> 6 / 7 if worth it.
A study re-run with the fast path (W2 on 4 seeds) is the check that the results hold.
