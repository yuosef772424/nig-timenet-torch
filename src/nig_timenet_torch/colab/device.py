"""PURPOSE: The device a Colab job runs on: report it, assert it, prove a tensor lands on it, record it (rule E1); a
    GPU job on a CPU VM fails before the job starts.
TAGS: device report, device assert, cuda cpu tpu, smoke compute, rule e1, device json, torch_tpu
PITFALLS: nothing here installs or replaces torch (Colab ships a CUDA build): a build without CUDA is an error that
    says so; the job's device and its config's device must be the same; ``torch_mod`` is injectable for tests;
    ``"tpu"`` (2026-12-10) is a Colab TPU VM's ``torch_tpu`` backend (``torch.tpu``, the PrivateUse1 device): its
    name is recorded in ``gpu_name``, its torch build has no CUDA.

The device a Colab job runs on: report it, assert it, record it (rule E1).

TF's "GPU" runs were CPU runs for months (a ``tensorflow-cpu`` pin). Here a job names the device it expects
(``"cuda"`` or ``"cpu"``); ``assert_device`` fails BEFORE the job starts when the VM cannot give it, ``device_report``
is the record written next to the results (``env.json`` of the bundle, ``device.json`` of the job, ``setup.json`` of
the notebook), and a smoke computation proves a tensor really lands on the device. Colab ships a CUDA build of
torch, so nothing here ever installs or replaces torch: when the installed build has no CUDA, the error says so and
stops.
"""

import platform
import sys
from datetime import UTC, datetime

EXPECTED = ("cuda", "cpu", "tpu")


class DeviceError(RuntimeError):
    """The VM cannot provide the device a job expects (the message says what to change)."""


def _torch():
    import torch

    return torch


def tpu_available(torch) -> bool:
    """A ``torch_tpu`` device is the current accelerator (``torch.accelerator``: torch_tpu refuses outside callers of
    ``torch.tpu.is_available``)."""
    acc = getattr(torch, "accelerator", None)
    try:
        cur = acc.current_accelerator() if acc is not None and acc.is_available() else None
        return bool(cur is not None and cur.type == "tpu" and acc.device_count() > 0)
    except Exception:          # noqa: BLE001 - a broken TPU runtime reports "no TPU", the assert then says so
        return False


def tpu_name(torch) -> str:
    try:
        return str(torch.tpu.get_device_name(0))
    except Exception:          # noqa: BLE001 - torch_tpu may keep the name internal
        return "tpu"


def synchronize(device_type: str, torch_mod=None) -> None:
    """Wait for the device's queued work (timing, smoke checks); a no-op on cpu."""
    torch = torch_mod or _torch()
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "tpu":
        torch.accelerator.synchronize()


def device_report(expected: str | None = None, torch_mod=None) -> dict:
    """Plain-dict record of the device situation; JSON-serialisable."""
    torch = torch_mod or _torch()
    available = bool(torch.cuda.is_available())
    rep = {"expected": expected, "used": "cuda" if available else "cpu", "cuda_available": available,
           "torch_version": str(torch.__version__), "torch_cuda_build": getattr(torch.version, "cuda", None),
           "device_count": int(torch.cuda.device_count()) if available else 0, "gpu_name": None,
           "gpu_capability": None, "gpu_memory_gb": None, "python": sys.version.split()[0],
           "platform": platform.platform(), "recorded_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    if available:
        props = torch.cuda.get_device_properties(0)
        rep.update(gpu_name=torch.cuda.get_device_name(0), gpu_capability=list(torch.cuda.get_device_capability(0)),
                   gpu_memory_gb=round(props.total_memory / 2**30, 2))
    elif expected == "tpu" and tpu_available(torch):
        rep.update(used="tpu", device_count=int(torch.accelerator.device_count()), gpu_name=tpu_name(torch))
    return rep


def assert_device(expected: str, torch_mod=None) -> dict:
    """The device report if the VM gives ``expected``; else DeviceError. A GPU job never falls back to CPU."""
    if expected not in EXPECTED:
        raise DeviceError(f"expected device must be one of {EXPECTED}, got {expected!r}")
    rep = device_report(expected, torch_mod)
    if expected == "cuda" and not rep["cuda_available"]:
        if rep["torch_cuda_build"] is None:
            raise DeviceError(f"the job expects cuda but torch {rep['torch_version']} is a CPU-only build; Colab's own "
                              f"torch is CUDA-enabled, so this VM's torch was replaced (do not reinstall torch: use a "
                              f"fresh runtime)")
        raise DeviceError("the job expects cuda but no GPU is visible: Runtime > Change runtime type > T4 GPU, "
                          "then restart the session")
    if expected == "tpu" and rep["used"] != "tpu":
        raise DeviceError("the job expects tpu but no torch_tpu device is visible: Runtime > Change runtime type > "
                          "TPU (v5e), whose torch has the torch_tpu backend")
    if expected == "cpu":
        rep["used"] = "cpu"
    return rep


def smoke_compute(expected: str, torch_mod=None) -> dict:
    """A small matmul on the expected device; returns where the result tensor really lives. Raises DeviceError when
    that is not the expected device (e.g. cuda reported but the allocation lands on cpu)."""
    torch = torch_mod or _torch()
    dev = torch.device(expected)
    x = torch.ones((64, 64), device=dev)
    y = (x @ x).sum()
    synchronize(expected, torch)
    landed = y.device.type
    if landed != expected:
        raise DeviceError(f"a tensor allocated for {expected} landed on {landed}")
    return {"device": landed, "checksum": float(y)}
