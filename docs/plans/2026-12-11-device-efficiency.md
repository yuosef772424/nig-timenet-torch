# Device efficiency per price: L4 vs TPU v6e for the paid runtime (owner 2026-12-11)

Owner: "compute the efficiency if a TPU or a GPU of the paid plan is used tomorrow: which gives the best efficiency
per price, L4 or v6e; use the best methods to reach the top speed of each device; we measure on the v5e now, the L4
can be estimated." Measured here: the v5e (Colab runtime, 4-CPU quota, the other jobs paused). Estimated: the L4 (from
our T4 measurements and the vendor specs) and the v6e (from the v5e measurements and the vendor specs). Prices: a
research agent's report (community measurements; Google publishes no per-runtime rate).

## Prices and specs (research agent, sources in the session; not official)

| device | compute units / h | USD / h (at $9.99 per 100 CU) | peak BF16 dense | HBM bandwidth |
|---|---|---|---|---|
| L4 | 1.5 - 1.9 | 0.15 - 0.19 | 121 TFLOPS | 300 GB/s |
| TPU v5e-1 | about 2.9 | about 0.29 | 197 TFLOPS | 819 GB/s |
| TPU v6e-1 | about 4.1 | about 0.41 | 918 TFLOPS | 1638 GB/s |

Unverified: the rates (one source reports increases from 29 Oct 2026), the host CPUs / RAM of the L4 and v6e runtimes
(one guide: L4 = 12 cores, 52 GiB), and that the Colab v6e is one chip.

## What our model needs

1.2 M parameters, batches of about 512 rows (whole timestamps, so the row count varies, 512 .. about 610). On every
device measured so far the time of a step is mostly host work and op launches, not arithmetic (T4: CPU 196 ms a step,
GPU work 61 ms; `docs/audit/2026-12-07-speed/PLAN.md`). Peak TFLOPS therefore say little; what pays is (1) fewer
launches per model (vmap: K models in one launch, `trainer/ensemble.py`), (2) a compiled step (one graph instead of
thousands of ops), (3) a host that keeps up.

## v5e, measured (Y365d recipe, batch 512, CPUs free)

Forward + backward of the real losses (`readers/vmap_bench.py --math-sdpa`, fixed 512-row batches):

| models in one step (vmap) | ms a step | ms per model | throughput vs one |
|---|---|---|---|
| 1 (plain) | 129 | 129 | 1.0 x |
| 8 | 365 | 46 | 2.8 x |
| 16 | 613 | 38 | 3.4 x |
| 32 | 1179 | 37 | 3.5 x |

A step of K models costs about 47 ms + 35 ms x K: past K = 16 the chip itself is the limit (eager: every op unfused).

One real epoch, fold 0 (94,852 rows, 184 steps, validation of every seed; `readers/stack_bench.py`):
one plain model 224 s; 8 stacked seeds 368 s, 46 s per model (4.9 x). Both are FIRST epochs, which on the TPU
include one compile per batch row count (earlier: first epoch 217 s, later ones 33.5 s). Steady state from the step
times: about 30 s an epoch for one model, about 14 s per model for 8 stacked (validation of the 8 seeds, run one by
one, is then about 40 % of it).

torch.compile (backend "tpu") on fixed 512-row batches (`vmap_bench.py --compile`):

| step | ms a step | first call (compile) |
|---|---|---|
| one model, compiled | **7.6** | 26 s |
| 8 models vmapped, compiled | 331 (no gain over eager) | 48 s |
| 16 models vmapped, compiled | compile fails: HBM out of memory (24 GB of temporaries) | - |

The compiled single step is 17 x the eager one: the whole forward + backward runs as one XLA program, the host only
launches it. vmap does not compile well here (its batched graph needs far more memory and is not faster), so on a TPU
the fast path is ONE compiled model at a time, the seeds one after another, NOT vmap. It needs one batch shape: today
the batches are whole timestamps (512 .. about 610 rows), so every row count compiles again (26 s each, about 100
counts); padded batches of a fixed row count (pad rows weighted 0 in every loss) are the condition.

## One study, per device

A study = 7 folds x 8 seeds x about 6 epochs (early stopping; 8 at most) = about 336 model-epochs at the 100k-row cap.

| device, method | s per model-epoch | study hours | USD per study | status |
|---|---|---|---|---|
| T4, 2 processes (until now) | about 60 | 5 - 6 (4 seeds) | - | measured (free tier) |
| v5e, eager, 8 stacked (works today) | about 14 | about 1.5 - 2 (with the first-epoch compiles) | about 0.5 | measured |
| v5e, compiled, padded batches, seeds in turn | about 3 - 5 (1.4 s of steps + validation and the fold's own work) | about 0.5 | about 0.15 | step measured; padding not built |
| v6e, compiled, padded batches | about 2 - 4 | about 0.3 - 0.4 | about 0.15 | estimated: chip 2 - 4 x the v5e, host work unchanged |
| L4, inductor compile + 8 stacked or 3 - 4 processes (works today but the compile) | about 8 - 12 | about 1 per arm, 2 - 3 arms side by side | about 0.1 - 0.15 per arm | estimated from the T4 (eager 147 ms, compiled 73 - 90 ms a step) |
| L4, compile + CUDA graphs, padded batches | about 3 - 5 | about 0.4 | about 0.07 | estimated |

Below about 5 s a model-epoch the fixed work of a fold (building the data, about 6 s a seed; the test report and
tables; Drive writes) is a large part of the time, so the price per hour weighs more than the chip.

## Reading (the lead's decision)

1. Price per hour is the L4's (about 0.17 USD against 0.41 for the v6e: 2.4 x). For the v6e to be cheaper per study
   it must finish a study 2.4 x faster than the L4. With our small model that only happens with a compiled step on
   padded batches, and then the fixed per-fold work (build, reports, Drive) caps the gain on both devices.
2. Tomorrow: **the L4**. Our code runs there today (CUDA, compile with varying shapes, several processes, the vmap
   trainer); the TPU's fast path needs padded batches first, and the young torch_tpu backend (one process holds the
   chip, every shape compiles) has cost us time twice.
3. The fastest methods for the L4, in order: data on the device (done), the vmap trainer with 8 seeds per process
   (done), 2 - 3 arms side by side, bf16 autocast, `torch.compile` of the stacked step, then padded batches + CUDA
   graphs. Measure the first hour (`stack_bench.py`, `vmap_bench.py --compile` on `cuda`) before the full rounds.
4. Build padded batches next (they serve both devices): a fixed row count per batch, pad rows weighted 0 in every loss
   and term, a test that the losses and gradients equal the unpadded batch. If the v6e is offered later, the compiled
   single step (7.6 ms on the v5e) makes it the fastest device; the price decides then.

Not verified: the prices (community figures), the host of the Colab L4 / v6e runtimes, every L4 and v6e number above
(estimates), and that the 7.6 ms compiled step holds with the real batch order and the optimizer step included.
