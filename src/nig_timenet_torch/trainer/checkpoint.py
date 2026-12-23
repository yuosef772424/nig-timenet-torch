"""PURPOSE: The run folder's checkpoint files: atomic save / load of the resumable training state (``checkpoint.pt``)
    and of the best epoch's weights (``best.pt`` + ``best_meta.json``).
TAGS: checkpoint, resume, best weights, atomic write, run folder, weights_only, torch save
PITFALLS: ``checkpoint.pt`` is the state after the LAST finished epoch and is never overwritten by the best weights
    (resume must equal an uninterrupted run); the state dict's keys are written by ``Trainer._state`` and
    ``staged._Loop._save``, renaming one orphans old checkpoints. ``weights_only=True``: only tensors and plain
    containers load. Writes go to ``<name>.tmp`` then ``os.replace``. ``writer.json`` names the process the folder
    belongs to: the newest claim wins and the older process stops at its next save (two runtimes on one folder).

Checkpoint files of a run folder (ROADMAP T1; TF source: trainer/checkpoints.py, simplified).

``checkpoint.pt``  training state after the last finished epoch: model, Kendall log-variances, optimizer, tracker
                   state, history, RunIdentity. Resume continues from exactly this, so it is NOT replaced by the
                   best weights at the end of fit (TF re-saved after restoring the best weights, which made a
                   resumed run differ from an uninterrupted one).
``best.pt``        model weights of the best epoch (+ ``best_meta.json``: value, epoch, metric).
Every write goes to a temp file first and is moved into place with os.replace (a Colab disconnect cannot leave a
half-written file). Loading uses ``weights_only=True``: only tensors and plain containers are accepted.
"""

import json
import os
import socket
import uuid
from pathlib import Path

import torch

__all__ = ["CHECKPOINT", "BEST", "BEST_META", "WRITER", "RunFolderTakenError", "claim", "save_checkpoint",
           "load_checkpoint", "save_best", "load_best"]

CHECKPOINT, BEST, BEST_META, WRITER = "checkpoint.pt", "best.pt", "best_meta.json", "writer.json"
#: folder -> the token this process claimed it with
_CLAIMS: dict[Path, str] = {}


class RunFolderTakenError(RuntimeError):
    """Another process claimed the run folder after this one: going on would mix two runs in one checkpoint."""


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def claim(run_dir) -> None:
    """Make this process the writer of ``run_dir``. It never waits and never refuses, so the folder of a dead runtime
    resumes at once; a process that lost its folder learns it from ``save_checkpoint`` / ``save_best``. Call it only
    once the resume is accepted: a refused run must not take the folder. None (a run without a folder) is a no-op."""
    if run_dir is None:
        return
    token = uuid.uuid4().hex
    who = {"token": token, "host": socket.gethostname(), "pid": os.getpid()}
    _atomic_write(Path(run_dir) / WRITER, lambda p: p.write_text(json.dumps(who, sort_keys=True), encoding="utf-8"))
    _CLAIMS[Path(run_dir).resolve()] = token


def _check_claim(run_dir) -> None:
    mine, path = _CLAIMS.get(Path(run_dir).resolve()), Path(run_dir) / WRITER
    if mine is None or not path.is_file():
        return
    who = json.loads(path.read_text(encoding="utf-8"))
    if who["token"] != mine:
        raise RunFolderTakenError(f"{run_dir} was taken over by process {who['pid']} on {who['host']}: this run stops "
                                  "so that the two do not write one checkpoint; give each run its own run_dir")


def save_checkpoint(run_dir: Path, state: dict) -> None:
    _check_claim(run_dir)
    _atomic_write(Path(run_dir) / CHECKPOINT, lambda p: torch.save(state, p))


def load_checkpoint(run_dir: Path) -> dict | None:
    path = Path(run_dir) / CHECKPOINT
    return torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else None


def save_best(run_dir: Path, weights: dict, meta: dict) -> None:
    _check_claim(run_dir)
    _atomic_write(Path(run_dir) / BEST, lambda p: torch.save(weights, p))
    _atomic_write(Path(run_dir) / BEST_META, lambda p: p.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8"))


def load_best(run_dir: Path) -> dict:
    path = Path(run_dir) / BEST
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the checkpoint records a best epoch but best weights are missing")
    return torch.load(path, map_location="cpu", weights_only=True)
