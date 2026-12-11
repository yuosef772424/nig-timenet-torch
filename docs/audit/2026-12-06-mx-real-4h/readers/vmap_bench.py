"""2026-12-11 (owner: train several models at once with vmap on the TPU VM): what K models stacked with torch.func
cost a train step, against one model, on one device. Measures forward + backward (no optimizer step) of the job's
model on fixed-size batches, for K = 1, 2, 4, 8:
  - "loss": the trainer's own losses (compute_losses on the vmapped outputs), if they run under vmap;
  - "surrogate": the mean of every output tensor (the model's compute only), always.
Usage: vmap_bench.py JOB.json DEVICE [--fold -1] [--steps 20] [--ks 1,2,4,8] [--math-sdpa] [--compile]
--compile (2026-12-11, owner: the fastest way per device): the loss (single) and the vmapped grad (stacked) through
torch.compile (backend "tpu" on a TPU, inductor on a GPU); the batches here have a fixed row count, so one graph."""
import argparse
import copy
import json
import time

import torch
from torch.func import functional_call, grad, stack_module_state, vmap

from nig_timenet_torch.colab.device import tpu_available
from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.rolling import rolling_folds


def math_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """scaled_dot_product_attention as plain matmuls (torch_tpu's fused kernel does not run under vmap:
    "Cannot access storage of TensorWrapper")."""
    s = q @ k.transpose(-2, -1) * (scale if scale is not None else q.shape[-1] ** -0.5)
    if is_causal:
        n, m = q.shape[-2], k.shape[-2]
        s = s.masked_fill(torch.ones(n, m, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else s + attn_mask
    w = torch.softmax(s, dim=-1)
    if dropout_p > 0:
        w = torch.nn.functional.dropout(w, dropout_p)
    return w @ v


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif tpu_available(torch):
        torch.accelerator.synchronize()


def build(job: str, device: str, fold: int):
    config = json.load(open(job))["config"]
    config["device"], config["train"]["compile"] = device, None
    cfg = from_dict(rolling_job.RollingConfig, config)
    settings, rolling = rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)
    art = run_common.load_data(settings)
    f = rolling_folds(art.dataset, rolling)[fold]
    run = rolling_run._fold_run(settings, rolling, art, f, 0, "/tmp/vmap_bench", "/tmp/vmap_bench/ckpt")
    steps.build(run)
    return run


def timed(fn, n: int) -> float:
    for _ in range(3):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    sync()
    return (time.perf_counter() - t) / n * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("device")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--math-sdpa", action="store_true", help="attention as plain matmuls (vmap on torch_tpu)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the step (fixed batch shape)")
    a = ap.parse_args()
    if a.math_sdpa:
        torch.nn.functional.scaled_dot_product_attention = math_sdpa
    run = build(a.job, a.device, a.fold)
    tr, fs = run.trainer, run.fit_settings
    dev = tr.device
    x, y = run.x["train"], run.y["train"]
    bs = fs.batch_size
    idx = torch.randperm(len(x))[: bs * (a.steps + 3)].reshape(-1, bs)
    xb, yb = x[idx[0]].to(dev), {k: v[idx[0]].to(dev) for k, v in y.items()}
    model = tr.model.train()
    res = {"device": str(dev), "batch": bs, "params": sum(p.numel() for p in model.parameters())}

    backend = None if not a.compile else ("tpu" if dev.type == "tpu" else "inductor")
    loss_fn = (lambda xx, yy: tr.compute_losses(xx, yy, training=True)[0])  # noqa: E731
    if backend:
        loss_fn = torch.compile(loss_fn, backend=backend)

    def one():
        tr.optimizer.zero_grad(set_to_none=True)
        loss_fn(xb, yb).backward()
    t0 = time.perf_counter()
    one()
    sync()
    res["single_first_s"] = round(time.perf_counter() - t0, 1)
    res["single_loss_ms"] = timed(one, a.steps)
    print("VMAP " + json.dumps(res), flush=True)

    for k in (int(s) for s in a.ks.split(",")):
        res.update(stacked(tr, model, k, xb, yb, a.steps, backend))
        print("VMAP " + json.dumps(res), flush=True)


def stacked(tr, model, k: int, xb, yb, n: int, backend: str | None = None) -> dict:
    """ms of one vmapped grad over k stacked copies of ``model`` (the surrogate, then the trainer's losses)."""
    params, buffers = stack_module_state([copy.deepcopy(model) for _ in range(k)])
    base = copy.deepcopy(model).to("meta")

    def surrogate(out) -> torch.Tensor:
        return sum(v.float().mean() for v in out.values() if torch.is_tensor(v) and v.is_floating_point())

    def f_sur(p, b, xx):
        return surrogate(functional_call(base, (p, b), (xx,)))

    def f_loss(p, b, xx, yy):
        out = functional_call(base, (p, b), (xx,))
        return tr.compute_losses(xx, yy, training=True, outputs=out)[0]

    res = {}
    wrap = (lambda f: torch.compile(f, backend=backend)) if backend else (lambda f: f)  # noqa: E731
    if not backend:
        g_sur = vmap(grad(f_sur), in_dims=(0, 0, None), randomness="different")
        res[f"k{k}_surrogate_ms"] = timed(lambda: g_sur(params, buffers, xb), n)
    try:
        g_loss = wrap(vmap(grad(f_loss), in_dims=(0, 0, None, None), randomness="different"))
        t0 = time.perf_counter()
        g_loss(params, buffers, xb, yb)
        sync()
        res[f"k{k}_first_s"] = round(time.perf_counter() - t0, 1)
        res[f"k{k}_loss_ms"] = timed(lambda: g_loss(params, buffers, xb, yb), n)
    except Exception as e:          # noqa: BLE001 (a probe: report why the losses do not vmap)
        res[f"k{k}_loss_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res

if __name__ == "__main__":
    main()
