"""PURPOSE: Where a rolling fold's time goes: one fold x seed phase by phase (load, split, build, fit per epoch, test,
    battery, table), then the train step alone (data on CPU / device, profiler top operators, host-sync sites).
TAGS: benchmark, profile, speed, train step, phases, gpu utilisation
PITFALLS: a GPU shared with another job gives slower, noisier numbers (the shares between phases still hold);
    ``--epochs`` shortens the fit (the per-epoch time is what matters); the fold is the LAST one by default (the
    largest train window).
Usage: python -m nig_timenet_torch.doctor.bench --config JOB.json [--fold -1] [--seed 0] [--epochs 2] [--steps 60]
    [--out /content/bench]"""
import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from nig_timenet_torch.colab.device import tpu_available
from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.trainer.groups import group_batches, row_groups
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.prediction_table import write_table
from nig_timenet_torch.workflow.rolling import rolling_folds

__all__ = ["main"]


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif tpu_available(torch):
        torch.accelerator.synchronize()


@contextmanager
def _timed(times: dict, name: str):
    _sync()
    t = time.perf_counter()
    yield
    _sync()
    times[name] = time.perf_counter() - t
    print(f"bench: {name} {times[name]:.1f} s", flush=True)


def _batches(trainer, x, batch_size: int, n: int) -> list[torch.Tensor]:
    b = group_batches(row_groups(x), batch_size) if trainer.group_channel else list(
        torch.randperm(len(x)).split(batch_size))
    return [torch.as_tensor(i, dtype=torch.long) for i in list(b)[:n]]


def step_times(run, n: int) -> dict:
    """ms per train step on the trained model: batches gathered on the CPU and moved (as now) / already on the device;
    and the forward pass alone."""
    tr, fs = run.trainer, run.fit_settings
    dev = tr.device
    x, y = run.x["train"], run.y["train"]
    ix = _batches(tr, x, fs.batch_size, n)
    out = {}

    def loop(get):
        for i in ix[:5]:                   # warm-up
            tr.train_step(*get(i), grad_clip_norm=fs.grad_clip_norm, as_tensors=True)
        _sync()
        t = time.perf_counter()
        for i in ix:
            tr.train_step(*get(i), grad_clip_norm=fs.grad_clip_norm, as_tensors=True)
        _sync()
        return (time.perf_counter() - t) / len(ix) * 1000

    out["step_ms_data_on_cpu"] = loop(lambda i: (x[i].to(dev), {k: v[i].to(dev) for k, v in y.items()}))
    xd, yd = x.to(dev), {k: v.to(dev) for k, v in y.items()}
    ixd = [i.to(dev) for i in ix]
    pos = {id(a): b for a, b in zip(ix, ixd, strict=True)}
    out["step_ms_data_on_device"] = loop(lambda i: (xd[pos[id(i)]], {k: v[pos[id(i)]] for k, v in yd.items()}))
    tr.model.eval()
    with torch.no_grad():
        _sync()
        t = time.perf_counter()
        for i in ixd:
            tr.model(xd[i])
        _sync()
    out["forward_ms"] = (time.perf_counter() - t) / len(ixd) * 1000
    out["batch_rows"] = int(sum(len(i) for i in ix) / len(ix))
    acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA]
                                                     if torch.cuda.is_available() else [])
    with torch.profiler.profile(activities=acts) as prof:
        for i in ixd[:10]:
            tr.train_step(xd[i], {k: v[i] for k, v in yd.items()}, grad_clip_norm=fs.grad_clip_norm, as_tensors=True)
        _sync()
    key = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
    print(prof.key_averages().table(sort_by=key, row_limit=15), flush=True)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15), flush=True)
    ev = prof.key_averages()
    out["kernels_per_step"] = sum(e.count for e in ev if e.device_type == torch.autograd.DeviceType.CUDA) // 10 \
        if torch.cuda.is_available() else None
    return out


def sync_sites(run) -> None:
    """One train step with torch.cuda's sync debug mode: every operation that waits for the device prints the line of
    our code that called it (the sites to remove before CUDA graphs or compile can help)."""
    if not torch.cuda.is_available():
        print("bench: --sync-trace needs CUDA", flush=True)
        return
    import traceback
    import warnings
    tr, fs = run.trainer, run.fit_settings
    dev = tr.device
    ix = _batches(tr, run.x["train"], fs.batch_size, 2)
    xb, yb = run.x["train"][ix[0]].to(dev), {k: v[ix[0]].to(dev) for k, v in run.y["train"].items()}
    tr.train_step(xb, yb, grad_clip_norm=fs.grad_clip_norm, as_tensors=True)     # warm-up
    torch.cuda.synchronize()
    sites: dict[str, int] = {}

    def show(message, category, filename, lineno, file=None, line=None):
        ours = [f for f in traceback.extract_stack() if "nig_timenet_torch" in f.filename and "bench.py" not in
                f.filename]
        key = " <- ".join(f"{f.filename.split('nig_timenet_torch/')[-1]}:{f.lineno} {f.line}" for f in ours[-3:][::-1])
        sites[key] = sites.get(key, 0) + 1

    old = warnings.showwarning
    warnings.showwarning = show
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            tr.train_step(xb, yb, grad_clip_norm=fs.grad_clip_norm, as_tensors=True)
        finally:
            torch.cuda.set_sync_debug_mode("default")
            warnings.showwarning = old
    print(f"bench: {sum(sites.values())} syncs in one train step at {len(sites)} sites", flush=True)
    for k, n in sorted(sites.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d} x {k}", flush=True)


def op_sources(run, ops: list[str], n: int = 3, depth: int = 8) -> None:
    """Print, for each op name in `ops` (e.g. aten::fill_), the Python call sites that launch it most in n steps."""
    tr, fs = run.trainer, run.fit_settings
    dev = tr.device
    ix = _batches(tr, run.x["train"], fs.batch_size, n)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_stack=True) as prof:
        for i in ix:
            tr.train_step(run.x["train"][i].to(dev), {k: v[i].to(dev) for k, v in run.y["train"].items()},
                          grad_clip_norm=fs.grad_clip_norm, as_tensors=True)
        _sync()
    for op in ops:
        rows = sorted((e for e in prof.key_averages(group_by_stack_n=depth) if e.key == op), key=lambda e: -e.count)
        print(f"== {op}: {sum(e.count for e in rows) // n} a step", flush=True)
        for e in rows[:8]:
            here = [f for f in e.stack if "nig_timenet_torch" in f][:4] or e.stack[:3]
            print(f"  {e.count // n:6d}  " + " <- ".join(here), flush=True)


def _config(path: str, epochs: int, sets: list[str]) -> dict:
    """The job's config with the epochs and the ``--set KEY=JSON`` overrides (a value that is not JSON is a string)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    config = raw.get("config", raw)
    config["train"] = {**config.get("train", {}), "epochs": epochs}
    for kv in sets:
        k, v = kv.split("=", 1)
        node = config
        *keys, last = k.split(".")
        for key in keys:
            node = node.setdefault(key, {})
        try:
            node[last] = json.loads(v)
        except json.JSONDecodeError:      # a bare string (a path)
            node[last] = v
    return config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage:")[0])
    ap.add_argument("--config", required=True, help="a job json (docs/jobs/...) or its 'config' object")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default="/content/bench")
    ap.add_argument("--set", action="append", default=[], help="config override KEY=JSON, e.g. batch_size=2048")
    ap.add_argument("--compile", default="", help="torch.compile mode of the model ('' = off)")
    ap.add_argument("--compile-loss", default="", help="torch.compile mode of the whole forward + loss "
                    "(trainer.compute_losses; the backward is compiled with it) ('' = off)")
    ap.add_argument("--amp", default="", help="autocast dtype of the train step: '' (off) | bf16 | fp16")
    ap.add_argument("--steps-only", action="store_true", help="skip fit / test / battery: build, then the step timing")
    ap.add_argument("--stacks", default="", help="comma-separated ops (aten::fill_,...): where one step launches them")
    ap.add_argument("--sync-trace", action="store_true", help="print where each host-device sync of one step is")
    a = ap.parse_args(argv)
    config = _config(a.config, a.epochs, a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = from_dict(rolling_job.RollingConfig, config)
    settings, rolling = rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)
    times: dict = {}
    with _timed(times, "load_data"):
        art = run_common.load_data(settings)
    folds = rolling_folds(art.dataset, rolling)
    fold = folds[a.fold]
    with _timed(times, "prepare_split"):
        run = rolling_run._fold_run(settings, rolling, art, fold, a.seed, out, out / "ckpt")
    with _timed(times, "build"):
        steps.build(run)
    if a.compile:
        run.trainer.model.compile(mode=a.compile, dynamic=True)     # in place, as TrainSettings.compile
    if a.compile_loss == "tpu":
        from nig_timenet_torch.workflow.flat_run import compile_losses
        run.trainer.compute_losses = compile_losses(run.trainer.compute_losses, "", "tpu")
        a.compile_loss = ""
    if a.compile_loss:
        tr = run.trainer
        tr.compute_losses = torch.compile(tr.compute_losses, mode=a.compile_loss, dynamic=True)
    if a.amp:
        run.trainer.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[a.amp]
    if a.sync_trace:
        sync_sites(run)
    if a.stacks:
        op_sources(run, a.stacks.split(","))
    if a.steps_only:
        st = step_times(run, a.steps)
        print("BENCH " + json.dumps({"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                                     "phases_s": times, **st}, default=str), flush=True)
        return 0
    epoch_t = [time.perf_counter()]

    def on_epoch(row):
        _sync()
        epoch_t.append(time.perf_counter())
        print(f"bench: epoch {len(epoch_t) - 1} {epoch_t[-1] - epoch_t[-2]:.1f} s", flush=True)

    with _timed(times, "fit"):
        steps.fit(run, on_epoch=on_epoch)
    with _timed(times, "test_step"):
        steps.test_step(run)
    with _timed(times, "battery_step"):
        steps.battery_step(run)
    with _timed(times, "write_table"):
        write_table(run.out / "test_table.parquet", run.extra["tables"]["test"], run.ident)
    ep = [b - c for b, c in zip(epoch_t[1:], epoch_t[:-1], strict=True)]
    st = step_times(run, a.steps)
    n_train = len(run.idx["train"])
    res = {"device": str(run.device), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
           "fold": fold.index, "n_train": n_train, "n_val": len(run.idx["val"]), "n_test": len(run.idx["test"]),
           "batch_size": run.fit_settings.batch_size, "epoch_s": ep, "phases_s": times, **st,
           "params": sum(p.numel() for p in run.trainer.model.parameters())}
    steps_per_epoch = n_train / max(st["batch_rows"], 1)
    res["train_steps_s_per_epoch"] = steps_per_epoch * st["step_ms_data_on_cpu"] / 1000
    print("BENCH " + json.dumps(res, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
