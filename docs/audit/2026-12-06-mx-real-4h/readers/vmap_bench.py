"""2026-12-11 (owner: train several models at once with vmap on the TPU VM): what K models stacked with torch.func
cost a train step, against one model, on one device. Measures forward + backward (no optimizer step) of the job's
model on fixed-size batches, for K = 1, 2, 4, 8:
  - "loss": the trainer's own losses (compute_losses on the vmapped outputs), if they run under vmap;
  - "surrogate": the mean of every output tensor (the model's compute only), always.
Usage: vmap_bench.py JOB.json DEVICE [--fold -1] [--steps 20] [--ks 1,2,4,8]"""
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
    a = ap.parse_args()
    run = build(a.job, a.device, a.fold)
    tr, fs = run.trainer, run.fit_settings
    dev = tr.device
    x, y = run.x["train"], run.y["train"]
    bs = fs.batch_size
    idx = torch.randperm(len(x))[: bs * (a.steps + 3)].reshape(-1, bs)
    xb, yb = x[idx[0]].to(dev), {k: v[idx[0]].to(dev) for k, v in y.items()}
    model = tr.model.train()
    res = {"device": str(dev), "batch": bs, "params": sum(p.numel() for p in model.parameters())}

    def one():
        tr.optimizer.zero_grad(set_to_none=True)
        tr.compute_losses(xb, yb, training=True)[0].backward()
    res["single_loss_ms"] = timed(one, a.steps)

    for k in (int(s) for s in a.ks.split(",")):
        res.update(stacked(tr, model, k, xb, yb, a.steps))
        print("VMAP " + json.dumps(res), flush=True)


def stacked(tr, model, k: int, xb, yb, n: int) -> dict:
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
    g_sur = vmap(grad(f_sur), in_dims=(0, 0, None), randomness="different")
    res[f"k{k}_surrogate_ms"] = timed(lambda: g_sur(params, buffers, xb), n)
    try:
        g_loss = vmap(grad(f_loss), in_dims=(0, 0, None, None), randomness="different")
        res[f"k{k}_loss_ms"] = timed(lambda: g_loss(params, buffers, xb, yb), n)
    except Exception as e:          # noqa: BLE001 (a probe: report why the losses do not vmap)
        res[f"k{k}_loss_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res

if __name__ == "__main__":
    main()
